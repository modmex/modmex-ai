"""An agent used as a tool runs natively async inside an async run."""
from __future__ import annotations

import asyncio
import time

import pytest

from modmex_ai import Agent, FakeModel, ModelResponse, ToolCall
from modmex_ai.errors import RunTimeoutError
from modmex_ai.mcp import MCPClient, MCPClientConnection
from modmex_ai.models import Usage

from tests.mcp.test_auth_and_ttl import Wire


class AsyncOnlyModel(FakeModel):
    """Answers only through acomplete; the synchronous path is a test failure."""

    def __init__(self, responses, *, delay=0.0):
        super().__init__(responses)
        self.delay = delay
        self.cancelled = False

    def complete(self, request):
        raise AssertionError("the nested agent ran synchronously")

    async def acomplete(self, request):
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return super().complete(request)


def _call(name="specialist", call_id="c1"):
    return ToolCall(tool_call_id=call_id, name=name, arguments={"input": "check L1"})


def _manager(specialist, *responses, **options):
    return Agent(
        name="manager",
        instructions="Delegate.",
        tools=[specialist.as_tool(tool_name="specialist")],
        model=FakeModel([ModelResponse(tool_calls=[_call()]), *responses]),
        **options,
    )


def test_in_an_async_run_the_nested_agent_is_awaited():
    specialist = Agent(name="specialist", instructions="Check.", model=AsyncOnlyModel(["L1 is on time"]))
    result = asyncio.run(_manager(specialist, "It is on time.").run_async("go"))
    assert result.output == "It is on time."
    outputs = [item.output for item in result.items if item.type == "function_call_output"]
    assert outputs == ["L1 is on time"]


def test_a_nested_agent_with_mcp_works_in_an_async_run():
    wire = Wire(tools=("lookup",))
    specialist = Agent(
        name="specialist",
        instructions="Check.",
        mcp_clients=[MCPClientConnection(MCPClient("https://loads.test/mcp", http=wire))],
        model=FakeModel([ModelResponse(tool_calls=[_call("lookup", "inner")]), "L1 is on time"]),
    )
    result = asyncio.run(_manager(specialist, "It is on time.").run_async("go"))
    assert result.output == "It is on time."


def test_a_nested_agent_stops_when_the_calling_run_is_cancelled():
    model = AsyncOnlyModel(["late"], delay=5)
    specialist = Agent(name="specialist", instructions="Check.", model=model)
    manager = _manager(specialist, "unused")

    async def run():
        task = asyncio.create_task(manager.run_async("go"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    started = time.monotonic()
    asyncio.run(run())
    assert model.cancelled
    assert time.monotonic() - started < 2


def test_a_nested_agent_runs_within_the_calling_runs_time_budget():
    specialist = Agent(name="specialist", instructions="Check.", model=AsyncOnlyModel(["late"], delay=5))
    manager = _manager(specialist, "unused", execution_timeout=0.1)
    started = time.monotonic()
    with pytest.raises(RunTimeoutError):
        asyncio.run(manager.run_async("go"))
    assert time.monotonic() - started < 2


def test_the_event_loop_keeps_running_while_the_nested_agent_works():
    ticks = []
    specialist = Agent(name="specialist", instructions="Check.", model=AsyncOnlyModel(["done"], delay=0.2))
    manager = _manager(specialist, "ok")

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    async def run():
        tick = asyncio.create_task(ticker())
        try:
            return await manager.run_async("go")
        finally:
            tick.cancel()

    assert asyncio.run(run()).output == "ok"
    assert len(ticks) >= 5


def test_nested_usage_is_still_added_to_the_calling_run():
    inner = AsyncOnlyModel([ModelResponse(output_text="done", usage=Usage(input_tokens=5, output_tokens=2, total_tokens=7))])
    specialist = Agent(name="specialist", instructions="Check.", model=inner)
    outer = FakeModel(
        [
            ModelResponse(tool_calls=[_call()], usage=Usage(input_tokens=4, output_tokens=1, total_tokens=5)),
            ModelResponse(output_text="ok", usage=Usage(input_tokens=3, output_tokens=1, total_tokens=4)),
        ]
    )
    manager = Agent(name="manager", instructions="Delegate.", tools=[specialist.as_tool(tool_name="specialist")], model=outer)
    result = asyncio.run(manager.run_async("go"))
    assert result.usage.input_tokens == 12 and result.usage.output_tokens == 4


def test_a_synchronous_run_still_runs_the_nested_agent_synchronously():
    specialist = Agent(name="specialist", instructions="Check.", model=FakeModel(["L1 is on time"]))
    assert _manager(specialist, "It is on time.").run("go").output == "It is on time."
