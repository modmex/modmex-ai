from __future__ import annotations

from modmex_ai.errors import UnknownToolError, ToolExecutionError, ToolTimeoutError, ToolValidationError
from modmex_ai.budget import bounded_await, remaining_seconds
from time import perf_counter
from modmex_ai.models import ToolCall
from modmex_ai.tools.tool import Tool, ToolResult, _current_tool_call_id


class ToolExecutor:
    def __init__(self, tools: list[Tool], *, error_policy: str = "raise") -> None:
        if error_policy not in {"raise", "return_error"}:
            raise ValueError("Invalid tool error policy")
        self.error_policy = error_policy
        # Set once the run spent its tool calls: none runs any more, each is answered with that.
        self.spent = False
        self.tools = {tool.name: tool for tool in tools}
        #: Names offered to the model for the current inference (None: all of them).
        #: A call to another name is not run, even if the tool exists.
        self.available: set[str] | None = None

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self.tools.values()]

    def execute(self, tool_call: ToolCall, *, context: object = None) -> ToolResult:
        tool = self._resolve(tool_call)
        if tool is None:
            return self._unknown(tool_call)
        if self.spent:
            return self._not_run(tool_call)
        remaining_seconds()
        state = getattr(context, "state", None)
        if state is not None:
            state["current_tool_call_id"] = tool_call.tool_call_id
        started = perf_counter()
        outcome = "success"
        token = _current_tool_call_id.set(tool_call.tool_call_id)
        try:
            return ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                output=tool.run(tool_call.arguments, context=context),
            )
        except (ToolExecutionError, ToolValidationError) as error:
            outcome = type(error).__name__
            return self.failure(tool_call, error)
        except BaseException as error:
            outcome = type(error).__name__
            raise
        finally:
            _current_tool_call_id.reset(token)
            self._trace(context, tool_call, started, outcome)
            if state is not None:
                state.pop("current_tool_call_id", None)

    async def execute_async(
        self,
        tool_call: ToolCall,
        *,
        context: object = None,
    ) -> ToolResult:
        tool = self._resolve(tool_call)
        if tool is None:
            return self._unknown(tool_call)
        if self.spent:
            return self._not_run(tool_call)
        remaining_seconds()
        started = perf_counter()
        outcome = "success"
        token = _current_tool_call_id.set(tool_call.tool_call_id)
        try:
            return ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                output=await bounded_await(
                    tool.arun(tool_call.arguments, context=context)
                ),
            )
        except (ToolExecutionError, ToolValidationError) as error:
            outcome = type(error).__name__
            return self.failure(tool_call, error)
        except BaseException as error:
            outcome = type(error).__name__
            raise
        finally:
            _current_tool_call_id.reset(token)
            self._trace(context, tool_call, started, outcome)

    def _resolve(self, call: ToolCall) -> Tool | None:
        if self.available is not None and call.name not in self.available:
            return None
        return self.tools.get(call.name)

    def _unknown(self, call: ToolCall) -> ToolResult:
        """A call to a name the model was not offered (renamed, removed, or
        made up): with "return_error" the model is told, so it can pick again."""
        if self.error_policy == "raise":
            raise UnknownToolError(f"Unknown tool: {call.name}")
        names = sorted(self.available if self.available is not None else self.tools)
        message = (
            f"Not run: there is no tool named {call.name!r}. "
            "Use one of the tools you were given."
        )
        error = {"code": "unknown_tool", "retryable": False, "message": message}
        if len(names) <= 50:
            error["available_tools"] = names
        return ToolResult(
            tool_call_id=call.tool_call_id,
            name=call.name,
            output={"ok": False, "error": error},
        )

    @staticmethod
    def _not_run(call: ToolCall) -> ToolResult:
        message = (
            "Not run: there are no tool calls left. "
            "Answer now with what you have, and say what you could not check or do."
        )
        error = {"code": "tool_limit", "retryable": False, "message": message}
        return ToolResult(
            tool_call_id=call.tool_call_id,
            name=call.name,
            output={"ok": False, "error": error},
        )

    def failure(self, call: ToolCall, error: Exception) -> ToolResult:
        if self.error_policy == "raise":
            raise error
        # Remote requests for human input are control flow, not recoverable outages.
        from modmex_ai.mcp.errors import MCPInputRequired

        cause = error
        while cause is not None:
            if isinstance(cause, MCPInputRequired):
                raise cause
            cause = cause.__cause__
        if isinstance(error, ToolValidationError):
            code, message = "invalid_arguments", "Tool arguments are invalid."
        elif isinstance(error, ToolTimeoutError):
            code, message = "tool_timeout", (
                "The operation did not finish in time and may still complete. "
                "Do not claim success or repeat writes without verification."
            )
        else:
            code, message = "tool_failed", (
                "The operation could not be confirmed. Do not claim success or repeat writes without verification."
            )
        return ToolResult(
            tool_call_id=call.tool_call_id,
            name=call.name,
            output={
                "ok": False,
                "error": {"code": code, "retryable": False, "message": message},
            },
        )

    @staticmethod
    def _trace(context, call, started, outcome):
        trace = getattr(context, "trace", None)
        if trace is not None:
            try:
                trace.add(
                    "tool_execution",
                    call.name,
                    tool_call_id=call.tool_call_id,
                    duration_ms=(perf_counter() - started) * 1000,
                    outcome=outcome,
                )
            except Exception:
                pass
