"""A stream cut before its terminal event is an error, never a finished answer.

Each provider marks the end of a response (OpenAI Responses ``response.completed``,
Chat Completions a ``finish_reason``, Anthropic ``message_delta``/``message_stop``,
Bedrock ``messageStop``). Without it the text and tool calls received may be cut,
so nothing is acted on and a FallbackModel can try the next model.
"""
import asyncio
import json

import pytest

from modmex_ai import Agent, FallbackModel, FakeModel, tool
from modmex_ai.errors import IncompleteResponseError, ProviderError
from modmex_ai.models import ModelRequest, ModelStreamEventType
from modmex_ai.providers.anthropic.mapper import messages_stream_events, messages_stream_events_async
from modmex_ai.providers.bedrock.mapper import converse_stream_events, converse_stream_events_async
from modmex_ai.providers.openai import OpenAIResponsesModel
from modmex_ai.providers.openai.mapper import (
    chat_stream_events,
    chat_stream_events_async,
    responses_stream_events,
    responses_stream_events_async,
)

STREAM = {"headers": {}, "status_code": 200, "model": "m"}

RESPONSES_CUT = [
    {"type": "response.output_text.delta", "delta": "Booking"},
    {"type": "response.function_call_arguments.done", "call_id": "c1", "name": "book", "arguments": "{}"},
]
CHAT_CUT = [{"choices": [{"delta": {"content": "Hel"}}]}]
ANTHROPIC_CUT = [
    {"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": []}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
]
BEDROCK_CUT = [
    {"type": "contentBlockDelta", "contentBlockIndex": 0, "delta": {"text": "Hel"}},
]


async def _drain(events):
    return [event async for event in events]


async def _aiter(items):
    for item in items:
        yield item


@pytest.mark.parametrize(
    "events,cut",
    [
        (responses_stream_events, RESPONSES_CUT),
        (chat_stream_events, CHAT_CUT),
        (messages_stream_events, ANTHROPIC_CUT),
        (converse_stream_events, BEDROCK_CUT),
    ],
)
def test_a_cut_stream_raises_after_its_deltas(events, cut):
    received = []
    with pytest.raises(IncompleteResponseError):
        for event in events(cut, **STREAM):
            received.append(event)
    # What already arrived was handed over; no COMPLETED response follows it.
    assert received and all(e.type != ModelStreamEventType.COMPLETED for e in received)


@pytest.mark.parametrize(
    "events,cut",
    [
        (responses_stream_events_async, RESPONSES_CUT),
        (chat_stream_events_async, CHAT_CUT),
        (messages_stream_events_async, ANTHROPIC_CUT),
        (converse_stream_events_async, BEDROCK_CUT),
    ],
)
def test_a_cut_async_stream_raises(events, cut):
    with pytest.raises(IncompleteResponseError):
        asyncio.run(_drain(events(_aiter(cut), **STREAM)))


def test_terminal_events_still_complete_each_stream():
    chat = list(chat_stream_events([*CHAT_CUT, {"choices": [{"delta": {}, "finish_reason": "stop"}]}], **STREAM))
    anthropic = list(
        messages_stream_events(
            [
                *ANTHROPIC_CUT,
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                {"type": "message_stop"},
            ],
            **STREAM,
        )
    )
    bedrock = list(converse_stream_events([*BEDROCK_CUT, {"type": "messageStop", "stopReason": "end_turn"}], **STREAM))
    for events in (chat, anthropic, bedrock):
        assert events[-1].type == ModelStreamEventType.COMPLETED
        assert events[-1].response.output_text == "Hel"


def test_responses_incomplete_is_terminal_and_says_why():
    events = list(
        responses_stream_events(
            [
                {"type": "response.output_text.delta", "delta": "Long"},
                {
                    "type": "response.incomplete",
                    "response": {
                        "id": "r1",
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                        "output": [{"type": "message", "content": [{"type": "output_text", "text": "Long"}]}],
                    },
                },
            ],
            **STREAM,
        )
    )
    assert events[-1].type == ModelStreamEventType.COMPLETED
    assert events[-1].response.stop_reason == "max_tokens"


@pytest.mark.parametrize(
    "failure",
    [
        {"type": "response.failed", "response": {"id": "r1", "status": "failed", "error": {"code": "server_error", "message": "boom"}}},
        {"type": "error", "code": "server_error", "message": "boom"},
    ],
)
def test_responses_failure_events_raise_the_providers_reason(failure):
    with pytest.raises(ProviderError, match="boom") as raised:
        list(responses_stream_events([{"type": "response.output_text.delta", "delta": "x"}, failure], **STREAM))
    assert not isinstance(raised.value, IncompleteResponseError)


class _StreamHttp:
    def __init__(self, events):
        self.chunks = [f"data: {json.dumps(event)}\n\n".encode() for event in events]

    def post_json_stream(self, url, *, headers=None, data=None, timeout=None):
        yield from self.chunks


def test_an_agent_never_runs_a_tool_from_a_cut_stream():
    booked = []

    @tool
    def book(load_id: str = "L1") -> str:
        """Book the load."""
        booked.append(load_id)
        return "booked"

    model = OpenAIResponsesModel("gpt-test", api_key="k", http_client=_StreamHttp(RESPONSES_CUT[1:]))
    agent = Agent(name="dispatcher", instructions="Book loads.", tools=[book], model=model)

    with pytest.raises(IncompleteResponseError):
        list(agent.run_stream("Book L1"))
    assert booked == []


def test_fallback_takes_over_when_the_cut_comes_before_any_output():
    cut = OpenAIResponsesModel("gpt-test", api_key="k", http_client=_StreamHttp([]))
    model = FallbackModel([cut, FakeModel(["covered"])])

    events = list(model.stream(ModelRequest(messages=[])))

    # FakeModel streams its whole response as one item.
    assert events[-1].output_text == "covered"
