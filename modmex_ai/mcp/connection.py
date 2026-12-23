"""High-level MCP connections usable by :class:`modmex_ai.Agent`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from modmex_ai.http.async_client import AsyncHttpClient
from modmex_ai.mcp.client import MCPClient
from modmex_ai.mcp.tools import RemoteTool
from modmex_ai.mcp.client import MCPHeaders

if TYPE_CHECKING:
    import asyncio


class MCPClientConnection:
    """Bind one MCP client to an agent's remote tools.

    Discovery is lazy and asynchronous.  The connection caches the tool
    catalog until :meth:`invalidate_tools_cache` is called.
    """

    def __init__(
        self,
        url_or_client: str | MCPClient | None = None,
        *,
        client: MCPClient | None = None,
        headers: MCPHeaders | None = None,
        http: AsyncHttpClient | None = None,
        discover: bool = True,
    ) -> None:
        if client is not None and url_or_client is not None:
            raise ValueError("Provide either url_or_client or client, not both")
        source = client if client is not None else url_or_client
        if isinstance(source, MCPClient):
            if headers is not None or http is not None:
                raise ValueError(
                    "headers and http require a URL, "
                    "not an injected MCPClient"
                )
            self.client = source
            self._owns_client = False
        elif isinstance(source, str):
            self.client = MCPClient(
                source,
                headers=headers,
                http=http,
            )
            self._owns_client = True
        else:
            raise TypeError("MCPClientConnection requires a URL or MCPClient")
        self.discover_on_connect = discover
        self._tools: list[RemoteTool] | None = None
        self._connected = False
        # One discovery at a time: callers that arrive while it runs wait for it.
        self._connecting: asyncio.Task | None = None
        # Bumped by close/invalidate so a discovery started before them is not kept.
        self._generation = 0

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def tools(self) -> list[RemoteTool]:
        if self._tools is None:
            raise RuntimeError("MCP client is not connected; call await connect() first")
        return list(self._tools)

    async def connect(self) -> "MCPClientConnection":
        if self._connected and self._tools is not None:
            return self
        import asyncio  # not at import time: importing modmex_ai stays cheap on cold starts

        loop = asyncio.get_running_loop()
        task = self._connecting
        # A task of a finished or another event loop (a warm Lambda runs each
        # invocation on a new one) is not waited on: this loop starts its own.
        if task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(self._discover(self._generation))
            self._connecting = task
        try:
            # shield: a caller cancelled while waiting does not cancel the others' discovery.
            await asyncio.shield(task)
        finally:
            if task.done() and self._connecting is task:
                self._connecting = None
        return self

    async def _discover(self, generation: int) -> None:
        if self.discover_on_connect:
            await self.client.discover()
        tools = await self.client.list_tools()
        if generation == self._generation:
            self._tools = tools
            self._connected = True

    async def refresh_tools(self) -> list[RemoteTool]:
        if not self._connected:
            await self.connect()
        else:
            self._tools = await self.client.list_tools()
        return self.tools

    def invalidate_tools_cache(self) -> None:
        self._generation += 1
        self._connecting = None
        self._tools = None
        self._connected = False

    async def close(self) -> None:
        self._generation += 1
        self._connecting = None
        self._connected = False
        self._tools = None
        if self._owns_client:
            await self.client.close()

    async def __aenter__(self) -> "MCPClientConnection":
        return await self.connect()

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.close()


class MCPClientManager:
    """Connect and clean up a group of MCP client connections."""

    def __init__(self, connections: list[MCPClientConnection]) -> None:
        self.connections = list(connections)
        self.active_connections: list[MCPClientConnection] = []

    async def connect(self) -> list[MCPClientConnection]:
        import asyncio
        tasks = [asyncio.create_task(connection.connect()) for connection in self.connections]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._close_connections(reversed(self.connections))
            raise
        self.active_connections = list(self.connections)
        return list(self.active_connections)

    @property
    def clients(self) -> list[MCPClientConnection]:
        return list(self.active_connections)

    async def close(self) -> None:
        await self._close_connections(reversed(self.active_connections or self.connections))
        self.active_connections = []

    async def _close_connections(self, connections) -> None:
        for connection in connections:
            await connection.close()

    async def __aenter__(self) -> list[MCPClientConnection]:
        return await self.connect()

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.close()
