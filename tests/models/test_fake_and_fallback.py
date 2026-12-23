import pytest

from modmex_ai.models import FakeModel, FallbackModel, ModelRequest, ModelResponse


def test_fake_model_records_requests():
    model = FakeModel(["ok"])
    response = model.complete(ModelRequest(messages=[]))

    assert response.output_text == "ok"
    assert len(model.requests) == 1


def test_fake_model_raises_when_responses_are_exhausted():
    model = FakeModel([])

    with pytest.raises(AssertionError):
        model.complete(ModelRequest(messages=[]))


def test_fake_model_stream_yields_complete_response():
    model = FakeModel(["ok"])

    responses = list(model.stream(ModelRequest(messages=[])))

    assert responses[0].output_text == "ok"


def test_fallback_model_uses_next_model_after_failure():
    class BrokenModel:
        name = "broken"

        def complete(self, _request):
            raise RuntimeError("boom")

    fallback = FallbackModel([BrokenModel(), FakeModel([ModelResponse(output_text="ok")])])

    assert fallback.complete(ModelRequest(messages=[])).output_text == "ok"


def test_fallback_model_requires_models():
    with pytest.raises(ValueError):
        FallbackModel([])


def test_fallback_model_raises_last_error_when_all_fail():
    class BrokenModel:
        name = "broken"

        def complete(self, _request):
            raise RuntimeError("boom")

    fallback = FallbackModel([BrokenModel()])

    with pytest.raises(RuntimeError, match="boom"):
        fallback.complete(ModelRequest(messages=[]))


def test_fallback_model_stream_uses_first_model():
    fallback = FallbackModel([FakeModel(["ok"])])

    responses = list(fallback.stream(ModelRequest(messages=[])))

    assert responses[0].output_text == "ok"


import asyncio

from modmex_ai.errors import ProviderError, RunTimeoutError
from modmex_ai.models import ModelProfile, ModelStreamEvent, ModelStreamEventType


class _Broken:
    name = "broken"
    profile = ModelProfile(supports_structured_output=True)

    def __init__(self, error=None, emit_first=False):
        self.error = error or ProviderError("down", status_code=529)
        self.emit_first = emit_first
        self.calls = 0

    def complete(self, _request):
        self.calls += 1
        raise self.error

    def stream(self, _request):
        self.calls += 1
        if self.emit_first:
            yield ModelStreamEvent(type=ModelStreamEventType.TEXT_DELTA, text_delta="partial")
        raise self.error


def _ok(text="ok"):
    model = FakeModel([ModelResponse(output_text=text)])
    model.profile = ModelProfile(supports_structured_output=True, output_mode="json_schema")
    return model


def test_fallback_stream_uses_next_model_when_first_fails_before_output():
    fallback = FallbackModel([_Broken(), _ok()])
    events = list(fallback.stream(ModelRequest(messages=[])))
    assert events[-1].output_text == "ok"


def test_fallback_stream_does_not_switch_after_output_was_emitted():
    second = _ok()
    fallback = FallbackModel([_Broken(emit_first=True), second])
    with pytest.raises(ProviderError):
        list(fallback.stream(ModelRequest(messages=[])))
    assert second.requests == []


def test_fallback_does_not_retry_when_budget_is_exhausted():
    second = _ok()
    fallback = FallbackModel([_Broken(error=RunTimeoutError("budget")), second])
    with pytest.raises(RunTimeoutError):
        fallback.complete(ModelRequest(messages=[]))
    with pytest.raises(RunTimeoutError):
        list(fallback.stream(ModelRequest(messages=[])))
    assert second.requests == []


def test_fallback_async_complete_and_stream():
    async def run():
        response = await FallbackModel([_Broken(), _ok("async")]).acomplete(ModelRequest(messages=[]))
        events = [event async for event in FallbackModel([_Broken(), _ok("astream")]).astream(ModelRequest(messages=[]))]
        return response, events

    response, events = asyncio.run(run())
    assert response.output_text == "async"
    assert events[-1].output_text == "astream"


def test_fallback_profile_is_intersection_of_models():
    assert FallbackModel([_ok(), _ok()]).profile.supports_structured_output is True
    weak = FakeModel([])
    weak.profile = ModelProfile(supports_structured_output=False)
    mixed = FallbackModel([_ok(), weak]).profile
    assert mixed.supports_structured_output is False
    assert mixed.output_mode == "prompted_json"


def test_agent_async_run_falls_back():
    from modmex_ai import Agent

    agent = Agent(name="a", instructions="x", model=FallbackModel([_Broken(), _ok("from backup")]))
    assert asyncio.run(agent.run_async("hi")).output == "from backup"


def test_agent_with_tools_fails_fast_on_a_model_without_tool_support():
    from modmex_ai import Agent, tool

    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    model = FakeModel(["unused"], profile=ModelProfile(supports_tools=False))
    with pytest.raises(ValueError, match="does not support tools"):
        Agent(name="a", instructions="x", tools=[ping], model=model).run("hi")
    assert model.requests == []


def test_a_model_that_fails_is_logged_before_the_next_one_answers(caplog):
    class Broken(FakeModel):
        def complete(self, request):
            raise RuntimeError("schema too complex")

    request = ModelRequest(messages=[])
    FallbackModel([Broken([]), FakeModel(["ok"])]).complete(request)
    assert "schema too complex" in caplog.text


# --- 0.9: empty answers, programming errors and a timeout per model ---------

import asyncio as _asyncio

from modmex_ai.models import ModelSettings, ModelStreamEvent, ModelStreamEventType


class _Recording(FakeModel):
    """Answers like FakeModel and remembers the timeout each request carried."""

    def __init__(self, responses):
        super().__init__(responses)
        self.timeouts = []

    def complete(self, request):
        self.timeouts.append(request.settings.timeout if request.settings else None)
        return super().complete(request)


def test_an_empty_answer_goes_to_the_next_model():
    model = FallbackModel([FakeModel([ModelResponse(output_text="  ")]), FakeModel(["covered"])])
    assert model.complete(ModelRequest(messages=[])).output_text == "covered"


def test_the_last_models_empty_answer_is_returned_as_is():
    model = FallbackModel([FakeModel([""]), FakeModel([""])])
    assert model.complete(ModelRequest(messages=[])).output_text in ("", None)


def test_a_tool_call_alone_is_an_answer():
    from modmex_ai.models import ToolCall

    call = ModelResponse(tool_calls=[ToolCall(tool_call_id="c", name="lookup", arguments={})])
    model = FallbackModel([FakeModel([call]), FakeModel(["never"])])
    assert model.complete(ModelRequest(messages=[])).tool_calls[0].name == "lookup"


def test_an_empty_stream_goes_to_the_next_model_sync_and_async():
    def build():
        empty = ModelStreamEvent.completed(ModelResponse(output_text=None))

        class EmptyStream(FakeModel):
            def stream(self, request):
                yield empty

            async def astream(self, request):
                yield empty

        return FallbackModel([EmptyStream([]), FakeModel(["covered"])])

    assert list(build().stream(ModelRequest(messages=[])))[-1].output_text == "covered"

    async def run():
        return [event async for event in build().astream(ModelRequest(messages=[]))]

    assert _asyncio.run(run())[-1].output_text == "covered"


@pytest.mark.parametrize("bug", [TypeError("bad call"), AttributeError("no such field")])
def test_a_programming_error_is_raised_not_hidden_by_the_next_model(bug):
    class Buggy(FakeModel):
        def complete(self, request):
            raise bug

    second = FakeModel(["would hide it"])
    with pytest.raises(type(bug)):
        FallbackModel([Buggy([]), second]).complete(ModelRequest(messages=[]))
    assert second.requests == []


def test_attempt_timeout_caps_each_models_own_timeout():
    first, second = _Recording([ModelResponse(output_text="")]), _Recording(["ok"])
    model = FallbackModel([first, second], attempt_timeout=20)

    model.complete(ModelRequest(messages=[], settings=ModelSettings(timeout=60, max_tokens=5)))

    assert first.timeouts == [20] and second.timeouts == [20]


def test_attempt_timeout_keeps_a_shorter_timeout_and_sets_one_when_none_is_given():
    shorter, unset = _Recording(["a"]), _Recording(["b"])
    FallbackModel([shorter], attempt_timeout=20).complete(ModelRequest(messages=[], settings=ModelSettings(timeout=5)))
    FallbackModel([unset], attempt_timeout=20).complete(ModelRequest(messages=[]))
    assert shorter.timeouts == [5] and unset.timeouts == [20]
    with pytest.raises(ValueError):
        FallbackModel([unset], attempt_timeout=0)
