"""A tool's timeout: past it the run gets ToolTimeoutError, or the model is told (return_error)."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from modmex_ai import Agent, FakeModel, ModelResponse, ToolCall
from modmex_ai.errors import ToolExecutionError, ToolTimeoutError
from modmex_ai.tools import ToolExecutor, tool


def _call(name="slow"):
    return ToolCall(tool_call_id="c1", name=name, arguments={})


def test_an_async_tool_past_its_timeout_is_cancelled():
    cancelled = []

    @tool(timeout=0.05)
    async def slow():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    started = time.perf_counter()
    with pytest.raises(ToolTimeoutError, match="0.05 s"):
        asyncio.run(slow.arun({}))
    assert time.perf_counter() - started < 1
    assert cancelled == [True]


def test_a_blocking_tool_does_not_hold_the_event_loop_past_its_timeout():
    release = threading.Event()

    @tool(timeout=0.05)
    def slow():
        release.wait(5)
        return "late"

    started = time.perf_counter()
    try:
        with pytest.raises(ToolTimeoutError):
            asyncio.run(slow.arun({}))
    finally:
        release.set()
    assert time.perf_counter() - started < 1


def test_a_synchronous_run_bounds_both_kinds_of_tool():
    release = threading.Event()

    @tool(timeout=0.05)
    def blocking():
        release.wait(5)

    @tool(timeout=0.05)
    async def waiting():
        await asyncio.sleep(5)

    try:
        for slow in (blocking, waiting):
            started = time.perf_counter()
            with pytest.raises(ToolTimeoutError):
                slow.run({})
            assert time.perf_counter() - started < 1
    finally:
        release.set()


def test_a_tool_within_its_timeout_answers_and_keeps_its_errors():
    @tool(timeout=2)
    def quick(value: str, ctx=None):
        return {"value": value, "has_context": ctx is not None}

    @tool(timeout=2)
    def broken():
        raise RuntimeError("boom")

    assert quick.run({"value": "x"}, context=object()) == {"value": "x", "has_context": True}
    assert asyncio.run(quick.arun({"value": "y"})) == {"value": "y", "has_context": False}
    with pytest.raises(ToolExecutionError, match="boom") as raised:
        broken.run({})
    assert not isinstance(raised.value, ToolTimeoutError)


def test_with_return_error_the_model_is_told_the_tool_timed_out():
    @tool(timeout=0.05)
    async def slow():
        await asyncio.sleep(5)

    result = asyncio.run(ToolExecutor([slow], error_policy="return_error").execute_async(_call(), context=None))
    assert result.output["ok"] is False
    assert result.output["error"]["code"] == "tool_timeout"
    assert "may still complete" in result.output["error"]["message"]


def test_an_agent_answers_after_a_tool_times_out():
    @tool(timeout=0.05)
    async def slow():
        await asyncio.sleep(5)

    agent = Agent(
        name="a",
        instructions="Help.",
        tools=[slow],
        tool_error_policy="return_error",
        model=FakeModel([ModelResponse(tool_calls=[_call()]), "The lookup took too long."]),
    )
    assert asyncio.run(agent.run_async("go")).output == "The lookup took too long."


def test_a_timeout_must_be_positive():
    with pytest.raises(ValueError):
        tool(timeout=0)(lambda: None)
