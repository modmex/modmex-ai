"""MCP tools namespaced with a prefix and filtered per connection; an unknown
tool name is answered, not fatal, under tool_error_policy="return_error"."""
from __future__ import annotations

import asyncio
import json

import pytest

from modmex_ai import Agent, FakeModel, ModelResponse, ToolCall
from modmex_ai.errors import UnknownToolError
from modmex_ai.mcp import MCPClient, MCPClientConnection
from modmex_ai.tools import ToolExecutor, tool

from tests.mcp.test_auth_and_ttl import Wire as SignedWire


class Wire(SignedWire):
    """Also streams an unsigned call, whose body is still a dict."""

    async def post_json_stream(self, url, *, headers=None, data=None, timeout=None):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        async for chunk in super().post_json_stream(url, headers=headers, data=body, timeout=timeout):
            yield chunk


class StreamingFakeModel(FakeModel):
    async def astream(self, request):
        yield self.complete(request)


def _connection(wire, **options):
    return MCPClientConnection(MCPClient("https://crm.test/mcp", http=wire), **options)


def _called(wire) -> list[str]:
    """The tool names the server received in tools/call."""
    names = []
    for _, data in wire.sent:
        payload = json.loads(data) if isinstance(data, bytes) else data
        if payload["method"] == "tools/call":
            names.append(payload["params"]["name"])
    return names


def _call(name, call_id="c1"):
    return ToolCall(tool_call_id=call_id, name=name, arguments={})


def test_a_prefix_namespaces_the_model_names_and_the_server_still_gets_its_own():
    async def run():
        wire = Wire(tools=("search", "get_status"))
        connection = await _connection(wire, prefix="crm").connect()
        names = [tool.name for tool in connection.tools]
        schemas = [tool.schema()["name"] for tool in connection.tools]
        output = await connection.tools[0].arun({})
        return wire, names, schemas, output, connection.tools[0].remote_name

    wire, names, schemas, output, remote_name = asyncio.run(run())
    assert names == schemas == ["crm__search", "crm__get_status"]
    assert remote_name == "search"
    assert output == {"ok": True}
    assert _called(wire) == ["search"]


def test_the_separator_can_be_changed():
    async def run():
        connection = await _connection(Wire(tools=("search",)), prefix="crm", separator="-").connect()
        return [tool.name for tool in connection.tools]

    assert asyncio.run(run()) == ["crm-search"]


def test_two_servers_with_the_same_tool_name_work_side_by_side_with_prefixes():
    crm, billing = Wire(tools=("search",)), Wire(tools=("search",))
    agent = Agent(
        name="a",
        instructions="Help.",
        mcp_clients=[_connection(crm, prefix="crm"), _connection(billing, prefix="billing")],
        model=FakeModel([ModelResponse(tool_calls=[_call("billing__search")]), "done"]),
    )
    assert asyncio.run(agent.run_async("go")).output == "done"
    assert sorted(tool.name for tool in agent.tools) == ["billing__search", "crm__search"]
    assert _called(billing) == ["search"] and _called(crm) == []


def test_without_a_prefix_a_shared_name_still_fails_and_says_how_to_fix_it():
    agent = Agent(
        name="a",
        instructions="Help.",
        mcp_clients=[_connection(Wire(tools=("search",))), _connection(Wire(tools=("search",)))],
        model=FakeModel(["done"]),
    )
    with pytest.raises(ValueError, match="prefix"):
        asyncio.run(agent.run_async("go"))


def test_a_streamed_call_sends_the_server_its_own_name():
    """The streaming path (MCP progress) calls the server too, not only arun."""
    wire = Wire(tools=("search",))
    agent = Agent(
        name="a",
        instructions="Help.",
        mcp_clients=[_connection(wire, prefix="crm")],
        model=StreamingFakeModel([ModelResponse(tool_calls=[_call("crm__search")]), "done"]),
    )

    async def run():
        return [event async for event in agent.arun_stream("go")]

    asyncio.run(run())
    assert _called(wire) == ["search"]


def test_include_and_exclude_take_the_server_names():
    async def run():
        wire = Wire(tools=("search", "delete", "export"))
        only = await _connection(wire, prefix="crm", include=["search", "export"]).connect()
        without = await _connection(wire, prefix="crm", exclude=["delete"]).connect()
        both = await _connection(wire, include=["search", "delete"], exclude=["delete"]).connect()
        return [[tool.name for tool in c.tools] for c in (only, without, both)]

    only, without, both = asyncio.run(run())
    assert only == ["crm__search", "crm__export"]
    assert without == ["crm__search", "crm__export"]
    assert both == ["search"]


def test_an_included_tool_the_server_does_not_list_is_logged(caplog):
    async def run():
        return await _connection(Wire(tools=("search",)), include=["search", "gone"]).connect()

    with caplog.at_level("WARNING"):
        connection = asyncio.run(run())
    assert [tool.name for tool in connection.tools] == ["search"]
    assert "gone" in caplog.text


def test_a_refresh_is_filtered_and_prefixed_too():
    async def run():
        wire = Wire(tools=("search",))
        connection = await _connection(wire, prefix="crm", exclude=["delete"]).connect()
        wire.tools = ["search", "delete", "export"]
        return [tool.name for tool in await connection.refresh_tools()]

    assert asyncio.run(run()) == ["crm__search", "crm__export"]


def test_a_name_providers_would_reject_fails_on_connect():
    async def run():
        return await _connection(Wire(tools=("s" * 60,)), prefix="crm").connect()

    with pytest.raises(ValueError, match="64"):
        asyncio.run(run())


def test_a_prefixed_tool_keeps_the_connection_timeout():
    async def run():
        connection = await _connection(Wire(tools=("search",)), prefix="crm", tool_timeout=3).connect()
        return connection.tools[0].timeout

    assert asyncio.run(run()) == 3


@pytest.mark.parametrize(
    "options",
    [
        {"prefix": "crm#"},
        {"prefix": "crm.api"},
        {"prefix": ""},
        {"prefix": "crm", "separator": ":"},
        {"prefix": "crm", "separator": ""},
    ],
)
def test_prefix_and_separator_hold_only_what_providers_accept(options):
    with pytest.raises(ValueError):
        _connection(Wire(), **options)


def test_include_takes_a_list_not_a_string():
    with pytest.raises(TypeError):
        _connection(Wire(), include="search")


# An unknown tool name: answered under "return_error", fatal under "raise".


@tool
def lookup() -> str:
    """Look something up."""
    return "found"


def test_with_return_error_an_unknown_tool_is_answered_with_the_available_ones():
    result = ToolExecutor([lookup], error_policy="return_error").execute(_call("search"))
    error = result.output["error"]
    assert result.output["ok"] is False
    assert error["code"] == "unknown_tool"
    assert "'search'" in error["message"]
    assert error["available_tools"] == ["lookup"]


def test_with_raise_an_unknown_tool_still_ends_the_run():
    with pytest.raises(UnknownToolError):
        ToolExecutor([lookup]).execute(_call("search"))
    agent = Agent(
        name="a",
        instructions="Help.",
        tools=[lookup],
        model=FakeModel([ModelResponse(tool_calls=[_call("search")]), "done"]),
    )
    with pytest.raises(UnknownToolError):
        asyncio.run(agent.run_async("go"))


@pytest.mark.parametrize("mode", ["run", "run_async", "arun_stream"])
def test_an_agent_told_of_an_unknown_tool_picks_again(mode):
    """A name from before a rename (e.g. history from before a prefix was set)."""
    model = FakeModel(
        [
            ModelResponse(tool_calls=[_call("search", "c1")]),
            ModelResponse(tool_calls=[_call("lookup", "c2")]),
            "found it",
        ]
    )
    model.__class__ = StreamingFakeModel
    agent = Agent(name="a", instructions="Help.", tools=[lookup], tool_error_policy="return_error", model=model)
    if mode == "run":
        result = agent.run("go")
    elif mode == "run_async":
        result = asyncio.run(agent.run_async("go"))
    else:
        async def stream():
            events = [event async for event in agent.arun_stream("go")]
            return events[-1].result

        result = asyncio.run(stream())
    outputs = [item.output for item in result.items if item.type == "function_call_output"]
    assert outputs[0]["error"]["code"] == "unknown_tool"
    assert outputs[1] == "found"
    assert result.output == "found it"


def test_a_tool_the_selector_did_not_offer_is_not_run():
    ran = []

    @tool
    def hidden() -> str:
        """Not offered this turn."""
        ran.append(True)
        return "ran"

    agent = Agent(
        name="a",
        instructions="Help.",
        tools=[lookup, hidden],
        tool_selector=lambda ctx, names: ["lookup"],
        tool_error_policy="return_error",
        model=FakeModel([ModelResponse(tool_calls=[_call("hidden")]), "ok"]),
    )
    result = asyncio.run(agent.run_async("go"))
    assert ran == []
    output = next(item.output for item in result.items if item.type == "function_call_output")
    assert output["error"]["code"] == "unknown_tool"
    assert output["error"]["available_tools"] == ["lookup"]


def test_a_handoff_the_selector_did_not_offer_is_not_taken():
    agent = Agent(
        name="a",
        instructions="Help.",
        tools=[lookup],
        handoffs=["billing"],
        tool_selector=lambda ctx, names: ["lookup"],
        tool_error_policy="return_error",
        model=FakeModel([ModelResponse(tool_calls=[_call("transfer_to_billing")]), "stayed"]),
    )
    result = asyncio.run(agent.run_async("go"))
    assert result.handoff_target is None
    assert result.output == "stayed"
