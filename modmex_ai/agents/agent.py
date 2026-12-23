from __future__ import annotations

import json
import math
from modmex_ai.budget import execution_budget, bounded_await
from contextlib import aclosing
from typing import Any

from modmex_ai.agents.context import RunContext
from modmex_ai.agents.execution import AgentExecution
from modmex_ai.agents.handoff import Handoff, normalize_handoffs
from modmex_ai.agents.result import AgentResult
from modmex_ai.agents.stream import (
    AgentStreamEvent,
    AgentStreamEventType,
    MCPProgressEvent,
)
from modmex_ai.errors import OutputGuardrailTriggered, OutputValidationError
from modmex_ai.guardrails import (
    InputGuardrail,
    OutputGuardrail,
    ToolInputGuardrail,
    ToolOutputGuardrail,
    enforce_input_guardrails,
    enforce_output_guardrails,
)
from modmex_ai.messages import Message
from modmex_ai.models import (
    ModelClient,
    ModelResponse,
    ModelSettings,
    ModelStreamEvent,
    ModelStreamEventType,
    ProviderState,
    Usage,
)
from modmex_ai.schemas import dumps, schema_for_model, validate_model
from modmex_ai.sessions import SessionItem
from modmex_ai.tools import Tool, as_tool, tool as create_tool
from modmex_ai.mcp.tools import RemoteTool
from modmex_ai.tools.tool import ToolResult


_NESTED_USAGE_STATE_KEY = "__modmex_ai_nested_usage"


def _nested_output(result: AgentResult, ctx: Any) -> Any:
    if isinstance(ctx, RunContext):
        nested_usage = ctx.state.setdefault(_NESTED_USAGE_STATE_KEY, Usage())
        nested_usage.add(result.usage)
    return result.output


class _AgentTool(Tool):
    """The tool :meth:`Agent.as_tool` returns: async runs await the agent."""

    def __init__(self, agent: "Agent", func, **options: Any) -> None:
        super().__init__(func, **options)
        self.agent = agent

    async def _ainvoke(self, kwargs: dict[str, Any]) -> Any:
        ctx = kwargs.get("ctx")
        run = self.agent.run_async(kwargs["input"], context=ctx)
        result = await self._bounded(run)
        return _nested_output(result, ctx)


class Agent:
    def __init__(
        self,
        *,
        name: str,
        instructions: str,
        output_type: type[Any] | None = None,
        output_strict: bool = True,
        tools: list[Tool | Any] | None = None,
        mcp_clients: list[Any] | None = None,
        handoffs: list[str | Handoff] | None = None,
        model: ModelClient | None = None,
        settings: ModelSettings | None = None,
        max_tool_calls: int = 8,
        parallel_tool_calls: bool = False,
        tool_error_policy: str = "raise",
        tool_selector: Any = None,
        execution_timeout: float | None = None,
        input_guardrails: list[InputGuardrail] | None = None,
        output_guardrails: list[OutputGuardrail] | None = None,
        max_output_guardrail_retries: int = 0,
    ) -> None:
        if tool_error_policy not in {"raise", "return_error"}:
            raise ValueError("Invalid tool_error_policy")
        if execution_timeout is not None and (
            not math.isfinite(execution_timeout) or execution_timeout <= 0
        ):
            raise ValueError("execution_timeout must be finite and positive")
        self.tool_error_policy = tool_error_policy
        self.tool_selector = tool_selector
        self.execution_timeout = execution_timeout
        self.name = name
        self.instructions = instructions
        self.output_type = output_type
        self.output_strict = output_strict
        self.tools = [as_tool(value) for value in (tools or [])]
        self.mcp_clients = list(mcp_clients or [])
        # Names already attached from each connection.  This keeps repeated
        # agent runs idempotent while still rejecting collisions between
        # different MCP servers (or with local tools).
        self._mcp_tool_names: dict[int, set[str]] = {}
        self.handoffs = normalize_handoffs(handoffs)
        self.model = model
        self.settings = settings
        self.max_tool_calls = max_tool_calls
        self.parallel_tool_calls = parallel_tool_calls
        self.input_guardrails = input_guardrails or []
        self.output_guardrails = output_guardrails or []
        if max_output_guardrail_retries < 0:
            raise ValueError("max_output_guardrail_retries must be non-negative")
        self.max_output_guardrail_retries = max_output_guardrail_retries

    def add_tool(self, value: Tool | Any) -> Tool:
        registered = as_tool(value)
        self.tools.append(registered)
        return registered

    def tool(
        self,
        func: Any = None,
        *,
        name: str | None = None,
        description: str | None = None,
        input_guardrails: list[ToolInputGuardrail] | None = None,
        output_guardrails: list[ToolOutputGuardrail] | None = None,
        requires_approval: bool = False,
        approval_reason: str | None = None,
    ):
        def decorator(inner):
            return self.add_tool(
                create_tool(
                    inner,
                    name=name,
                    description=description,
                    input_guardrails=input_guardrails,
                    output_guardrails=output_guardrails,
                    requires_approval=requires_approval,
                    approval_reason=approval_reason,
                )
            )

        return decorator if func is None else decorator(func)

    def as_tool(
        self, *, tool_name: str | None = None, tool_description: str | None = None
    ) -> Tool:
        """This agent as a tool another agent can call with an ``input`` text.

        Called from a synchronous run it runs with :meth:`run`; from an async
        run (``run_async``, ``arun_stream``) it awaits :meth:`run_async`, so it
        does not block the event loop, it can use MCP servers, and it stops
        when the calling run is cancelled or out of time. Its usage is added
        to the calling run's.
        """
        def run_agent(input: str, ctx=None) -> Any:
            return _nested_output(self.run(input, context=ctx), ctx)

        return _AgentTool(
            self,
            run_agent,
            name=tool_name or self.name,
            description=tool_description or self.instructions,
        )

    def run(self, input: Any, **kwargs: Any) -> AgentResult:
        with execution_budget(self.execution_timeout):
            return self._run(input, **kwargs)

    async def run_async(self, input: Any, **kwargs: Any) -> AgentResult:
        with execution_budget(self.execution_timeout):
            return await bounded_await(self._run_async(input, **kwargs))

    async def arun(self, input: Any, **kwargs: Any) -> AgentResult:
        """Async run; same as :meth:`run_async`, named like ``arun_stream``/``Tool.arun``."""
        return await self.run_async(input, **kwargs)

    def run_stream(self, input: Any, **kwargs: Any):
        with execution_budget(self.execution_timeout):
            yield from self._run_stream(input, **kwargs)

    async def arun_stream(self, input: Any, **kwargs: Any):
        with execution_budget(self.execution_timeout):
            async with aclosing(self._arun_stream(input, **kwargs)) as events:
                while True:
                    try:
                        event = await bounded_await(anext(events))
                    except StopAsyncIteration:
                        return
                    yield event

    def _run(self, input: Any, **kwargs: Any) -> AgentResult:
        self._ensure_mcp_clients_connected()
        return self._run_execution(self._execution(input, **kwargs))

    async def _run_async(self, input: Any, **kwargs: Any) -> AgentResult:
        import asyncio
        await self._prepare_mcp_clients()
        execution = self._execution(input, **kwargs)
        acomplete = getattr(execution.model, "acomplete", None)
        while True:
            request = execution.next_request()
            with execution.model_call():
                response = (
                    await acomplete(request)
                    if callable(acomplete)
                    else await asyncio.to_thread(execution.model.complete, request)
                )
            step = execution.accept_response(response)
            if step.result is not None:
                return step.result
            async for _ in self._execute_tool_events(
                execution, step.tool_calls or [], streaming=False
            ):
                pass

    def _run_stream(self, input: Any, **kwargs: Any):
        self._ensure_mcp_clients_connected()
        execution = self._execution(input, **kwargs)
        while True:
            completed: ModelResponse | None = None
            request = execution.next_request()
            with execution.model_call():
                for raw_event in execution.model.stream(request):
                    event = self._model_stream_event(raw_event)
                    execution.observe_fragment()
                    if event.type == ModelStreamEventType.TEXT_DELTA:
                        if event.text_delta:
                            execution.observe_text()
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.TEXT_DELTA,
                            text_delta=event.text_delta or "",
                        )
                    elif event.type == ModelStreamEventType.THINKING_DELTA:
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.THINKING_DELTA,
                            text_delta=event.text_delta or "",
                        )
                    elif event.type == ModelStreamEventType.TOOL_CALL_DELTA:
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.TOOL_CALL_DELTA,
                            tool_call=event.tool_call,
                        )
                    elif event.type == ModelStreamEventType.COMPLETED:
                        completed = event.response
            if completed is None:
                raise RuntimeError("Model stream ended without a completed response")
            step, settled, error = self._settle(execution, completed)
            if settled is not None:
                yield settled
            if error is not None:
                raise error
            if step.rejected is not None:
                continue
            if step.result is not None:
                yield AgentStreamEvent(
                    type=AgentStreamEventType.HANDOFF
                    if step.result.handoff_target
                    else AgentStreamEventType.COMPLETED,
                    result=step.result,
                )
                return
            for tool_call in step.tool_calls or []:
                execution.begin_tool_call(tool_call)
                yield AgentStreamEvent(
                    type=AgentStreamEventType.TOOL_CALL_DELTA, tool_call=tool_call
                )
                tool_result = execution.executor.execute(
                    tool_call, context=execution.context
                )
                execution.accept_tool_result(tool_result)
                yield AgentStreamEvent(
                    type=AgentStreamEventType.TOOL_FINISHED,
                    tool_call=tool_call,
                    data={"output": tool_result.output},
                )

    async def _arun_stream(self, input: Any, **kwargs: Any):
        """Async counterpart of ``run_stream`` for models with native streaming."""
        import asyncio
        await self._prepare_mcp_clients()
        execution = self._execution(input, **kwargs)
        astream = getattr(execution.model, "astream", None)
        if not callable(astream):
            raise NotImplementedError("Model does not implement native async streaming")
        try:
            async with aclosing(self._arun_stream_events(execution, astream)) as events:
                async for event in events:
                    yield event
        except asyncio.CancelledError:
            execution.context.state["cancelled"] = True
            raise

    async def _arun_stream_events(self, execution: AgentExecution, astream):
        while True:
            completed: ModelResponse | None = None
            request = execution.next_request()
            with execution.model_call():
                async for raw_event in astream(request):
                    event = self._model_stream_event(raw_event)
                    execution.observe_fragment()
                    if event.type == ModelStreamEventType.TEXT_DELTA:
                        if event.text_delta:
                            execution.observe_text()
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.TEXT_DELTA,
                            text_delta=event.text_delta or "",
                        )
                    elif event.type == ModelStreamEventType.THINKING_DELTA:
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.THINKING_DELTA,
                            text_delta=event.text_delta or "",
                        )
                    elif event.type == ModelStreamEventType.TOOL_CALL_DELTA:
                        yield AgentStreamEvent(
                            type=AgentStreamEventType.TOOL_CALL_DELTA,
                            tool_call=event.tool_call,
                        )
                    elif event.type == ModelStreamEventType.COMPLETED:
                        completed = event.response
            if completed is None:
                raise RuntimeError("Model stream ended without a completed response")
            step, settled, error = self._settle(execution, completed)
            if settled is not None:
                yield settled
            if error is not None:
                raise error
            if step.rejected is not None:
                continue
            if step.result is not None:
                yield AgentStreamEvent(
                    type=AgentStreamEventType.HANDOFF
                    if step.result.handoff_target
                    else AgentStreamEventType.COMPLETED,
                    result=step.result,
                )
                return
            async with aclosing(
                self._execute_tool_events(
                    execution, step.tool_calls or [], streaming=True
                )
            ) as events:
                async for event in events:
                    yield event

    async def _tool_events(self, execution, tool_call, *, streaming):
        import asyncio
        yield AgentStreamEvent(
            type=AgentStreamEventType.TOOL_CALL_DELTA, tool_call=tool_call
        )
        tool = execution.executor.tools.get(tool_call.name)
        if (
            streaming
            and isinstance(tool, RemoteTool)
            and self.tool_error_policy == "raise"
            # A timed tool takes the buffered path, where its timeout applies.
            and tool.timeout is None
        ):
            stream = tool.stream(tool_call.arguments)
            tool_output = None
            try:
                async for event in stream:
                    if event["kind"] == "result":
                        tool_output = event["output"]
                        break
                    yield AgentStreamEvent(
                        type=AgentStreamEventType.MCP_PROGRESS,
                        tool_call=tool_call,
                        mcp_progress=MCPProgressEvent(data=event.get("data", {})),
                        data=event.get("data", {}),
                    )
            finally:
                await stream.aclose()
            if tool_output is None:
                raise asyncio.CancelledError
            tool_result = ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                output=tool_output,
            )
        else:
            tool_result = await execution.executor.execute_async(
                tool_call, context=execution.context
            )
        yield AgentStreamEvent(
            type=AgentStreamEventType.TOOL_FINISHED,
            tool_call=tool_call,
            data={"output": tool_result.output},
        )

    async def _execute_tool_events(self, execution, calls, *, streaming):
        import asyncio
        results = {}

        def accept(event):
            if event.type == AgentStreamEventType.TOOL_FINISHED:
                results[event.tool_call.tool_call_id] = ToolResult(
                    tool_call_id=event.tool_call.tool_call_id,
                    name=event.tool_call.name,
                    output=event.data["output"],
                )

        if not self.parallel_tool_calls:
            for call in calls:
                execution.begin_tool_call(call)
                async for event in self._tool_events(
                    execution, call, streaming=streaming
                ):
                    accept(event)
                    yield event
                execution.accept_tool_result(results[call.tool_call_id])
            return

        queue = asyncio.Queue()

        async def worker(call):
            try:
                async for event in self._tool_events(
                    execution, call, streaming=streaming
                ):
                    await queue.put(event)
            except BaseException as error:
                await queue.put(error)
            finally:
                await queue.put(None)

        tasks = []
        try:
            for call in calls:
                execution.begin_tool_call(call)
                tasks.append(asyncio.create_task(worker(call)))
            remaining = len(tasks)
            while remaining:
                event = await queue.get()
                if event is None:
                    remaining -= 1
                elif isinstance(event, BaseException):
                    raise event
                else:
                    accept(event)
                    yield event
            for call in calls:
                execution.accept_tool_result(results[call.tool_call_id])
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _run_execution(self, execution: AgentExecution) -> AgentResult:
        while True:
            request = execution.next_request()
            with execution.model_call():
                response = execution.model.complete(request)
            step = execution.accept_response(response)
            if step.result is not None:
                return step.result
            for tool_call in step.tool_calls or []:
                execution.begin_tool_call(tool_call)
                execution.accept_tool_result(
                    execution.executor.execute(tool_call, context=execution.context)
                )

    async def _prepare_mcp_clients(self) -> None:
        import asyncio
        tasks = [
            asyncio.create_task(client.connect())
            for client in self.mcp_clients
            # stale: a tools_ttl has passed, so the catalog is listed again.
            if not client.connected or getattr(client, "stale", False)
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self._sync_mcp_tools()

    def _ensure_mcp_clients_connected(self) -> None:
        for client in self.mcp_clients:
            if not client.connected:
                raise RuntimeError(
                    "Synchronous Agent execution requires connected MCP clients; "
                    "use await agent.run_async(...) or await client.connect() first"
                )
        self._sync_mcp_tools()

    def _sync_mcp_tools(self) -> None:
        """Mirror each connected MCP client's current catalog into ``self.tools``.

        Tools a server no longer lists are removed, and refreshed definitions
        replace stale ones, so the model is never offered a tool that is gone.
        """
        for client in self.mcp_clients:
            attached = self._mcp_tool_names.setdefault(id(client), set())
            current = {tool.name: tool for tool in client.tools}
            self.tools = [
                tool
                for tool in self.tools
                if not (tool.name in attached and tool.name not in current)
            ]
            for name, remote_tool in current.items():
                existing = next(
                    (index for index, tool in enumerate(self.tools) if tool.name == name),
                    None,
                )
                if existing is None:
                    self.tools.append(remote_tool)
                elif name in attached:
                    self.tools[existing] = remote_tool
                else:
                    raise ValueError(
                        f"Duplicate tool name from MCP client: {name}; give the "
                        "connection a prefix (MCPClientConnection(url, prefix=...)) "
                        "to namespace its tools"
                    )
            attached.clear()
            attached.update(current)

    def _execution(
        self,
        input: Any,
        *,
        model: ModelClient | None = None,
        context: RunContext | Any = None,
        provider_state: ProviderState | None = None,
        run_input_guardrails: bool = True,
        run_output_guardrails: bool = True,
    ) -> AgentExecution:
        active_model = model or self.model
        if active_model is None:
            raise ValueError(f"Agent {self.name!r} has no model")
        run_context = (
            context
            if isinstance(context, RunContext)
            else RunContext(input=input, context=context)
        )
        if run_input_guardrails:
            enforce_input_guardrails(input, self.input_guardrails, context=run_context)
        return AgentExecution(
            agent=self,
            model=active_model,
            input=input,
            context=run_context,
            provider_state=provider_state,
            run_output_guardrails=run_output_guardrails,
        )

    @staticmethod
    def _settle(execution: AgentExecution, completed: ModelResponse):
        """Accept a streamed response and say what its streamed text was.

        Returns the step, the event to yield (MESSAGE_COMPLETED, OUTPUT_REJECTED
        when the text must be taken back, or None for a response with no text
        that is not the answer), and the error to raise after it, if the answer
        was rejected for good.
        """
        text = completed.output_text or ""
        try:
            step = execution.accept_response(completed)
        except (OutputGuardrailTriggered, OutputValidationError) as error:
            rejected = AgentStreamEvent(
                type=AgentStreamEventType.OUTPUT_REJECTED,
                data={"text": text, "reason": str(error) or type(error).__name__, "retrying": False},
            )
            return None, rejected, error
        if step.rejected is not None:
            rejected = AgentStreamEvent(
                type=AgentStreamEventType.OUTPUT_REJECTED,
                data={"text": text, "reason": step.rejected, "retrying": True},
            )
            return step, rejected, None
        final = step.result is not None and not step.result.handoff_target
        if not text and not final:
            return step, None, None  # a bare tool call or handoff: no text to place
        completed_event = AgentStreamEvent(
            type=AgentStreamEventType.MESSAGE_COMPLETED,
            data={"text": text, "final": final},
        )
        return step, completed_event, None

    @staticmethod
    def _model_stream_event(
        value: ModelStreamEvent | ModelResponse,
    ) -> ModelStreamEvent:
        if isinstance(value, ModelResponse):
            return ModelStreamEvent.completed(value)
        if isinstance(value, ModelStreamEvent):
            return value
        raise TypeError("Model stream must yield ModelStreamEvent or ModelResponse")

    def _output_schema(self) -> dict[str, Any] | None:
        return schema_for_model(self.output_type) if self.output_type else None

    def _should_retry_output(
        self,
        *,
        output: Any,
        response_text: str | None,
        messages: list[Message | SessionItem],
        context: RunContext,
        retry_count: int,
    ) -> str | None:
        """Why the guardrails rejected ``output`` when another attempt is due."""
        try:
            enforce_output_guardrails(output, self.output_guardrails, context=context)
        except OutputGuardrailTriggered as error:
            if retry_count >= self.max_output_guardrail_retries:
                raise
            context.trace.add(
                "guardrail",
                f"{self.name}_output_retry",
                attempt=retry_count + 1,
                reason=str(error),
            )
            messages.extend(
                [
                    Message(role="assistant", content=response_text or ""),
                    Message(
                        role="developer",
                        content="The previous candidate output was rejected by an output guardrail: "
                        f"{error}. Produce a corrected replacement that fully satisfies the output schema and the guardrail rule.",
                    ),
                ]
            )
            return str(error) or type(error).__name__
        return None

    def _initial_messages(
        self, input: Any, *, include_output_schema_prompt: bool = True
    ) -> list[Message | SessionItem]:
        instructions = self.instructions
        if self.output_type and include_output_schema_prompt:
            instructions += (
                "\n\nReturn only JSON that matches this schema:\n"
                + json.dumps(schema_for_model(self.output_type), separators=(",", ":"))
            )
        return [
            Message(role="system", content=instructions),
            *self._input_messages(input),
        ]

    def _input_messages(self, input: Any) -> list[Message | SessionItem]:
        if isinstance(input, list) and all(
            isinstance(item, (Message, SessionItem, dict)) for item in input
        ):
            return [
                item
                if isinstance(item, (Message, SessionItem))
                else SessionItem(**item)
                if item.get("type")
                else Message(**item)
                for item in input
            ]
        return [
            Message(
                role="user", content=input if isinstance(input, str) else dumps(input)
            )
        ]

    def _parse_output(self, text: str | None) -> Any:
        if self.output_type is None:
            return text or ""
        if text is None:
            raise OutputValidationError(f"Agent {self.name!r} returned no output")
        # validate_model parses the JSON too, so malformed JSON is an
        # OutputValidationError like any other answer that misses the schema.
        return validate_model(text, self.output_type)

    def _handoff_schemas(self) -> list[dict[str, Any]]:
        return [handoff.schema() for handoff in self.handoffs]
