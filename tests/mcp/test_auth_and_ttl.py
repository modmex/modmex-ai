"""MCP requests signed by an ``auth`` (SigV4 for API Gateway IAM) and a tools cache that expires."""
from __future__ import annotations

import asyncio
import json

import pytest

from modmex_ai.agents import Agent
from modmex_ai.http.client import HttpResponse
from modmex_ai.mcp import MCPClient, MCPClientConnection
from modmex_ai.mcp import connection as connection_module
from modmex_ai.models import FakeModel


class Wire:
    """A transport that answers JSON-RPC and keeps what was sent."""

    def __init__(self, tools=("lookup",)):
        self.sent: list[tuple[dict, object]] = []
        self.tools = list(tools)
        self.fail = False

    async def post_json(self, url, *, headers=None, data=None, timeout=None):
        self.sent.append((dict(headers or {}), data))
        if self.fail:
            raise ConnectionError("down")
        payload = json.loads(data) if isinstance(data, bytes) else data
        method = payload["method"]
        if method == "tools/list":
            result = {"resultType": "complete", "tools": [{"name": name, "inputSchema": {}} for name in self.tools]}
        elif method == "tools/call":
            result = {"resultType": "complete", "content": [], "structuredContent": {"ok": True}}
        else:
            result = {"resultType": "complete", "capabilities": {}}
        return HttpResponse(status_code=200, headers={}, body={"jsonrpc": "2.0", "id": payload["id"], "result": result})

    async def post_json_stream(self, url, *, headers=None, data=None, timeout=None):
        self.sent.append((dict(headers or {}), data))
        payload = json.loads(data)
        body = {"jsonrpc": "2.0", "id": payload["id"], "result": {"resultType": "complete", "content": []}}
        yield f"data: {json.dumps(body)}\n\n".encode()


class Signer:
    def __init__(self):
        self.signed: list[tuple[str, str, dict, bytes]] = []

    def sign(self, method, url, headers, body):
        self.signed.append((method, url, dict(headers), body))
        return {**headers, "authorization": f"signed:{len(body)}"}


def test_auth_signs_the_exact_bytes_it_sends_non_ascii_included():
    async def run():
        wire, signer = Wire(), Signer()
        client = MCPClient("https://api.test/loads/mcp", http=wire, auth=signer)
        await client.call_tool("lookup", {"city": "Querétaro"})
        return wire, signer

    wire, signer = asyncio.run(run())
    (headers, data), (method, url, signed_headers, body) = wire.sent[-1], signer.signed[-1]
    assert data == body and isinstance(data, bytes)  # what was signed is what went out
    assert json.loads(body)["params"]["arguments"]["city"] == "Querétaro"
    assert (method, url) == ("POST", "https://api.test/loads/mcp")
    assert signed_headers["content-type"] == "application/json"
    assert headers["authorization"] == f"signed:{len(body)}"


def test_auth_signs_streamed_tool_calls_too():
    async def run():
        wire, signer = Wire(), Signer()
        client = MCPClient("https://api.test/mcp", http=wire, auth=signer)
        return wire, signer, [event async for event in client.stream_tool_call("lookup", {})]

    wire, signer, events = asyncio.run(run())
    assert events[-1]["kind"] == "result"
    assert wire.sent[-1][1] == signer.signed[-1][3]


def test_aws_sigv4_signs_for_execute_api():
    pytest.importorskip("botocore")
    from botocore.credentials import Credentials

    from modmex_ai.aws import AwsSigV4

    class Fixed:
        def get_frozen_credentials(self):
            return Credentials("AKIDEXAMPLE", "secret")

    async def run():
        wire = Wire()
        auth = AwsSigV4(region="us-east-1", service="execute-api", credentials=Fixed())
        connection = MCPClientConnection("https://api.test/mcp", http=wire, auth=auth)
        await connection.connect()
        return wire

    headers = asyncio.run(run()).sent[-1][0]
    assert "/us-east-1/execute-api/aws4_request" in headers["Authorization"]
    assert "X-Amz-Date" in headers


def test_auth_needs_a_url_not_an_injected_client():
    with pytest.raises(ValueError, match="auth"):
        MCPClientConnection(MCPClient("https://api.test/mcp", http=Wire()), auth=Signer())


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_stale_catalog_is_listed_again_on_the_agents_next_run(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(connection_module, "monotonic", clock)

    async def run():
        wire = Wire(tools=("lookup",))
        connection = MCPClientConnection("https://api.test/mcp", http=wire, tools_ttl=300, discover=False)
        agent = Agent(name="a", instructions="", mcp_clients=[connection], model=FakeModel(["one", "two", "three"]))
        await agent.run_async("go")
        wire.tools = ["lookup", "book"]  # the server is deployed with a new tool
        clock.now += 299
        await agent.run_async("go")
        before = sorted(tool.name for tool in agent.tools)
        clock.now += 1
        assert connection.stale
        await agent.run_async("go")
        return before, sorted(tool.name for tool in agent.tools), connection.stale

    before, after, stale = asyncio.run(run())
    assert before == ["lookup"]
    assert after == ["book", "lookup"]
    assert stale is False


def test_a_failed_refresh_keeps_the_cached_catalog(monkeypatch, caplog):
    clock = Clock()
    monkeypatch.setattr(connection_module, "monotonic", clock)

    async def run():
        wire = Wire()
        connection = MCPClientConnection("https://api.test/mcp", http=wire, tools_ttl=60, discover=False)
        await connection.connect()
        clock.now += 61
        wire.fail = True
        await connection.connect()
        return connection

    connection = asyncio.run(run())
    assert [tool.name for tool in connection.tools] == ["lookup"]
    assert connection.stale is False  # waits another ttl before trying again
    assert "keeping the cached ones" in caplog.text


def test_without_a_ttl_the_catalog_never_goes_stale(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(connection_module, "monotonic", clock)

    async def run():
        connection = MCPClientConnection("https://api.test/mcp", http=Wire(), discover=False)
        await connection.connect()
        clock.now += 10**6
        return connection.stale

    assert asyncio.run(run()) is False
    with pytest.raises(ValueError):
        MCPClientConnection("https://api.test/mcp", http=Wire(), tools_ttl=0)


def test_tool_timeout_bounds_each_of_the_servers_tool_calls():
    from modmex_ai.errors import ToolTimeoutError

    class SlowCalls(Wire):
        async def post_json(self, url, *, headers=None, data=None, timeout=None):
            if (json.loads(data) if isinstance(data, bytes) else data)["method"] == "tools/call":
                await asyncio.sleep(5)
            return await super().post_json(url, headers=headers, data=data, timeout=timeout)

    async def run():
        connection = MCPClientConnection("https://api.test/mcp", http=SlowCalls(), discover=False, tool_timeout=0.05)
        await connection.connect()
        [lookup] = connection.tools
        assert lookup.timeout == 0.05
        with pytest.raises(ToolTimeoutError):
            await lookup.arun({})

    asyncio.run(run())
