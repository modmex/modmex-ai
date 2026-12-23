"""Where each streamed message ends, whether its text is the answer, thinking
kept apart from it, and an answer an output guardrail rejects after streaming."""
from __future__ import annotations

import asyncio

import pytest

from modmex_ai import Agent, FakeModel, GuardrailResult, ModelResponse, ToolCall
from modmex_ai.agents.stream import AgentStreamEventType as Event
from modmex_ai.errors import OutputGuardrailTriggered, OutputValidationError
from modmex_ai.models import AnthropicSettings, ModelRequest, ModelSettings, ModelStreamEvent, ModelStreamEventType
from modmex_ai.messages import Message
from modmex_ai.providers.anthropic.mapper import (
    THINKING_UPDATES_BETA,
    beta_headers,
    messages_stream_events,
    to_messages_payload,
)
from modmex import BaseModel


def _text(text):
    return ModelStreamEvent(type=ModelStreamEventType.TEXT_DELTA, text_delta=text)


def _thinking(text):
    return ModelStreamEvent(type=ModelStreamEventType.THINKING_DELTA, text_delta=text)


class ScriptedModel(FakeModel):
    """Streams each scripted turn: its events, then its completed response."""

    def __init__(self, turns):
        super().__init__([])
        self.turns = list(turns)

    def stream(self, request):
        self.requests.append(request)
        events, response = self.turns.pop(0)
        yield from events
        yield ModelStreamEvent.completed(response)

    async def astream(self, request):
        for event in self.stream(request):
            yield event


def lookup() -> str:
    """Look it up."""
    return "found"


def _narrating_model():
    return ScriptedModel(
        [
            (
                [_thinking("Checking the load first."), _text("Let me check.")],
                ModelResponse(output_text="Let me check.", tool_calls=[ToolCall(tool_call_id="c1", name="lookup", arguments={})]),
            ),
            ([_text("It is "), _text("on time.")], ModelResponse(output_text="It is on time.")),
        ]
    )


def _events(agent, mode):
    if mode == "sync":
        return list(agent.run_stream("go"))

    async def run():
        return [event async for event in agent.arun_stream("go")]

    return asyncio.run(run())


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_narration_before_a_tool_is_marked_not_final_and_the_answer_final(mode):
    agent = Agent(name="a", instructions="Help.", tools=[lookup], model=_narrating_model())
    events = _events(agent, mode)
    messages = [event.data for event in events if event.type == Event.MESSAGE_COMPLETED]
    assert messages == [
        {"text": "Let me check.", "final": False},
        {"text": "It is on time.", "final": True},
    ]
    kinds = [event.type for event in events]
    # The narration's end comes before the tool runs; the answer's before COMPLETED.
    assert kinds.index(Event.MESSAGE_COMPLETED) < kinds.index(Event.TOOL_FINISHED)
    assert kinds[-2:] == [Event.MESSAGE_COMPLETED, Event.COMPLETED]
    assert events[-1].result.output == "It is on time."


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_thinking_streams_apart_from_the_answer_text(mode):
    agent = Agent(name="a", instructions="Help.", tools=[lookup], model=_narrating_model())
    events = _events(agent, mode)
    thinking = [event.text_delta for event in events if event.type == Event.THINKING_DELTA]
    text = "".join(event.text_delta for event in events if event.type == Event.TEXT_DELTA)
    assert thinking == ["Checking the load first."]
    assert "Checking" not in text


def test_a_bare_tool_call_has_no_message_event():
    model = ScriptedModel(
        [
            ([], ModelResponse(tool_calls=[ToolCall(tool_call_id="c1", name="lookup", arguments={})])),
            ([_text("done")], ModelResponse(output_text="done")),
        ]
    )
    events = list(Agent(name="a", instructions="Help.", tools=[lookup], model=model).run_stream("go"))
    assert [event.data for event in events if event.type == Event.MESSAGE_COMPLETED] == [{"text": "done", "final": True}]


# Anthropic: progress updates between tool calls come back as thinking blocks.


def _request(display):
    settings = ModelSettings(anthropic=AnthropicSettings(thinking_display=display))
    return ModelRequest(messages=[Message(role="user", content="hi")], settings=settings)


def test_thinking_display_updates_is_sent_with_its_beta():
    request = _request("updates")
    assert to_messages_payload(request, "claude-sonnet-5-5")["thinking"] == {"type": "adaptive", "display": "updates"}
    assert beta_headers(request) == [THINKING_UPDATES_BETA]
    assert beta_headers(_request("summarized")) == []


def test_an_anthropic_progress_update_streams_as_thinking_and_an_empty_one_not_at_all():
    stream = [
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 3}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "s0"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "Reading the rate sheet."}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "signature_delta", "signature": "s1"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "lookup"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
        {"type": "message_stop"},
    ]
    events = list(messages_stream_events(stream, headers={}, status_code=200, model="claude-sonnet-5-5"))
    assert [e.text_delta for e in events if e.type == ModelStreamEventType.THINKING_DELTA] == ["Reading the rate sheet."]
    assert not [e for e in events if e.type == ModelStreamEventType.TEXT_DELTA]
    final = events[-1].response
    assert final.output_text is None
    # Both blocks go back unchanged with the turn, signatures included.
    replay = final.tool_calls[0].provider_data["anthropic"]["content"]
    assert [block.get("signature") for block in replay[:2]] == ["s0", "s1"]
    assert replay[1]["thinking"] == "Reading the rate sheet."


# An output guardrail runs after the text streamed: the stream says to take it back.


class RejectFirst:
    name = "private_rates"

    def __init__(self):
        self.calls = 0

    def check(self, value, context=None):
        self.calls += 1
        if self.calls == 1:
            return GuardrailResult(passed=False, reason="mentions a private rate")
        return GuardrailResult(passed=True)


class RejectAll:
    name = "private_rates"

    def check(self, value, context=None):
        return GuardrailResult(passed=False, reason="mentions a private rate")


def _answers(*texts):
    return ScriptedModel([([_text(text)], ModelResponse(output_text=text)) for text in texts])


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_rejected_answer_is_taken_back_and_the_retry_is_final(mode):
    agent = Agent(
        name="a",
        instructions="Help.",
        model=_answers("Our rate is $1,200.", "I can't share that rate."),
        output_guardrails=[RejectFirst()],
        max_output_guardrail_retries=1,
    )
    events = _events(agent, mode)
    rejected = [event.data for event in events if event.type == Event.OUTPUT_REJECTED]
    assert rejected == [{"text": "Our rate is $1,200.", "reason": "mentions a private rate", "retrying": True}]
    assert [event.data for event in events if event.type == Event.MESSAGE_COMPLETED] == [
        {"text": "I can't share that rate.", "final": True}
    ]
    assert events[-1].result.output == "I can't share that rate."


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_rejected_answer_with_no_retry_left_is_taken_back_then_raised(mode):
    agent = Agent(name="a", instructions="Help.", model=_answers("Our rate is $1,200."), output_guardrails=[RejectAll()])
    seen = []

    with pytest.raises(OutputGuardrailTriggered):
        if mode == "sync":
            for event in agent.run_stream("go"):
                seen.append(event)
        else:
            async def run():
                async for event in agent.arun_stream("go"):
                    seen.append(event)

            asyncio.run(run())
    assert seen[-1].type == Event.OUTPUT_REJECTED
    assert seen[-1].data["retrying"] is False and seen[-1].data["text"] == "Our rate is $1,200."
    assert not [event for event in seen if event.type in {Event.MESSAGE_COMPLETED, Event.COMPLETED}]


class Answer(BaseModel):
    reply: str


def test_an_answer_that_fails_its_output_type_is_taken_back_too():
    agent = Agent(name="a", instructions="Help.", model=_answers("not json"), output_type=Answer)
    seen = []
    with pytest.raises(OutputValidationError):
        for event in agent.run_stream("go"):
            seen.append(event)
    assert seen[-1].type == Event.OUTPUT_REJECTED and seen[-1].data["retrying"] is False
