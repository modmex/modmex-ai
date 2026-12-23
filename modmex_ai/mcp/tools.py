"""Remote MCP tools adapted to the existing modmex-ai Tool contract."""

from __future__ import annotations

from typing import Any, Callable

from modmex_ai.tools.tool import Tool


class RemoteTool(Tool):
    """A tool an MCP server lists.

    ``name`` is what the model sees and calls; ``remote_name`` is the server's
    own name, the one every ``tools/call`` sends. They differ only when a
    connection adds a ``prefix``.
    """

    def __init__(
        self,
        client: Any,
        definition: dict[str, Any],
        *,
        name: str | None = None,
    ) -> None:
        self.client = client
        self.definition = definition
        self.remote_name: str = definition["name"]
        remote_name = self.remote_name
        async def invoke(**arguments: Any) -> Any:
            return await client.call_tool(remote_name, arguments, input_schema=definition.get("inputSchema"))
        super().__init__(invoke, name=name or remote_name, description=definition.get("description", ""))

    def renamed(self, name: str) -> "RemoteTool":
        """The same server tool, offered to the model as ``name``."""
        tool = RemoteTool(self.client, self.definition, name=name)
        tool.timeout = self.timeout
        tool.requires_approval = self.requires_approval
        tool.approval_reason = self.approval_reason
        tool.input_guardrails = list(self.input_guardrails)
        tool.output_guardrails = list(self.output_guardrails)
        return tool

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.definition.get("inputSchema", {"type": "object", "properties": {}}),
        }

    def _coerce_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Preserve the remote MCP schema instead of inspecting ``**arguments``."""
        return dict(arguments)

    async def stream(self, arguments: dict[str, Any] | str):
        """Yield MCP progress and return the final tool value.

        This is deliberately separate from ``invoke`` so normal Agent runs
        remain buffered and existing tool semantics are unchanged.
        """
        if isinstance(arguments, str):
            import json
            arguments = json.loads(arguments or "{}")
        async for event in self.client.stream_tool_call(
            self.remote_name,
            arguments,
            input_schema=self.definition.get("inputSchema"),
        ):
            if event["kind"] == "progress":
                yield event
                continue
            result = event["result"]
            if result.get("isError"):
                from modmex_ai.mcp.client import _content_text
                from modmex_ai.mcp.errors import MCPError
                raise MCPError(-32603, _content_text(result.get("content", [])), data=result)
            if "structuredContent" in result:
                yield {"kind": "result", "output": result["structuredContent"]}
                return
            from modmex_ai.mcp.client import _content_value
            yield {"kind": "result", "output": _content_value(result.get("content", []))}
            return
