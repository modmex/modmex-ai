from __future__ import annotations

from contextvars import ContextVar
import inspect
import json
import types
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

from modmex import BaseModel

from modmex_ai.approvals import (
    ApprovalDecision,
    ApprovalDecisionType,
    ApprovalPolicy,
    ApprovalRequest,
)
from modmex_ai.errors import (
    ApprovalRejected,
    ApprovalRequired,
    GuardrailTriggered,
    ToolExecutionError,
    ToolTimeoutError,
    ToolValidationError,
    RunTimeoutError,
)
from modmex_ai.guardrails import (
    ToolInputGuardrail,
    ToolOutputGuardrail,
    enforce_tool_input_guardrails,
    enforce_tool_output_guardrails,
)
from modmex_ai.schemas import (
    dumps,
    function_schema,
    schema_for_type,
    validate_tool_args,
)


_current_tool_call_id: ContextVar[str | None] = ContextVar("tool_call_id", default=None)


class ToolResult(BaseModel):
    tool_call_id: str
    name: str
    output: Any

    def to_message_content(self) -> str:
        return dumps(self.output)


class Tool:
    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        input_guardrails: list[ToolInputGuardrail] | None = None,
        output_guardrails: list[ToolOutputGuardrail] | None = None,
        requires_approval: bool = False,
        approval_reason: str | None = None,
        timeout: float | None = None,
    ) -> None:
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        self.func = func
        self.name = name or func.__name__
        self.description = description or inspect.getdoc(func) or ""
        self.signature = inspect.signature(func)
        self.type_hints = get_type_hints(func)
        self.input_guardrails = input_guardrails or []
        self.output_guardrails = output_guardrails or []
        self.requires_approval = requires_approval
        self.approval_reason = approval_reason
        #: Seconds the tool may run. Past it the run gets ToolTimeoutError (with
        #: tool_error_policy="return_error", the model is told). An async tool is
        #: cancelled; a synchronous one runs in a thread that keeps going.
        self.timeout = timeout

    def schema(self) -> dict[str, Any]:
        parameters = {}
        required = []
        for name, parameter in self.signature.parameters.items():
            if name in ("self", "context", "ctx"):
                continue
            annotation = self.type_hints.get(name, parameter.annotation)
            parameters[name] = schema_for_type(annotation)
            if parameter.default is inspect.Signature.empty:
                required.append(name)
        return function_schema(self.name, self.description, parameters, required)

    def run(self, arguments: dict[str, Any] | str, *, context: Any = None) -> Any:
        import asyncio
        try:
            kwargs = self._prepare_arguments(arguments, context=context)
            self._require_approval(kwargs, context=context)
            kwargs = self._with_context(kwargs, context=context)
            if self.timeout is not None and not inspect.iscoroutinefunction(self.func):
                output = self._call_in_thread(kwargs)
            else:
                output = self.func(**kwargs)
            if inspect.isawaitable(output):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    output = asyncio.run(self._bounded(output))
                else:
                    if inspect.iscoroutine(output):
                        output.close()
                    raise ToolExecutionError(
                        f"Tool {self.name!r} is async; use Tool.arun from an async runtime"
                    )
            enforce_tool_output_guardrails(
                output, self.output_guardrails, context=context
            )
            return output
        except (GuardrailTriggered, RunTimeoutError):
            raise
        except (ApprovalRequired, ApprovalRejected):
            raise
        except ToolValidationError:
            raise
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Tool {self.name!r} failed: {exc}") from exc

    async def arun(
        self, arguments: dict[str, Any] | str, *, context: Any = None
    ) -> Any:
        try:
            kwargs = self._prepare_arguments(arguments, context=context)
            self._require_approval(kwargs, context=context)
            kwargs = self._with_context(kwargs, context=context)
            output = await self._ainvoke(kwargs)
            enforce_tool_output_guardrails(
                output, self.output_guardrails, context=context
            )
            return output
        except (GuardrailTriggered, RunTimeoutError):
            raise
        except (ApprovalRequired, ApprovalRejected):
            raise
        except ToolValidationError:
            raise
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Tool {self.name!r} failed: {exc}") from exc

    async def _bounded(self, awaitable: Any) -> Any:
        import asyncio

        if self.timeout is None:
            return await awaitable
        try:
            return await asyncio.wait_for(awaitable, self.timeout)
        except asyncio.TimeoutError:
            raise self._timed_out() from None

    def _call_in_thread(self, kwargs: dict[str, Any]) -> Any:
        """Run a synchronous call within ``timeout``; the thread cannot be stopped."""
        import threading

        outcome: dict[str, Any] = {}
        finished = threading.Event()

        def done(value: Any, error: BaseException | None) -> None:
            outcome.update(value=value, error=error)
            finished.set()

        self._start_thread(kwargs, done)
        if not finished.wait(self.timeout):
            raise self._timed_out()
        if outcome["error"] is not None:
            raise outcome["error"]
        return outcome["value"]

    async def _acall_with_timeout(self, kwargs: dict[str, Any]) -> Any:
        import asyncio

        if inspect.iscoroutinefunction(self.func):
            return await self._bounded(self.func(**kwargs))
        # A blocking function runs in its own daemon thread: on the event loop it
        # would hold every coroutine past the timeout, and in asyncio.to_thread the
        # loop's shutdown (asyncio.run, a Lambda handler) would wait for it to end.
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def resolve(value: Any, error: BaseException | None) -> None:
            if future.done():
                return
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(value)

        def done(value: Any, error: BaseException | None) -> None:
            try:
                loop.call_soon_threadsafe(resolve, value, error)
            except RuntimeError:  # the loop closed after the timeout: nobody waits
                pass

        self._start_thread(kwargs, done)
        output = await self._bounded(future)
        return await output if inspect.isawaitable(output) else output

    def _start_thread(self, kwargs: dict[str, Any], done: Callable[[Any, BaseException | None], None]) -> None:
        import contextvars
        import threading

        context = contextvars.copy_context()

        def target() -> None:
            try:
                value = context.run(self.func, **kwargs)
            except BaseException as exc:  # handed to the caller
                done(None, exc)
            else:
                done(value, None)

        threading.Thread(target=target, name=f"tool-{self.name}", daemon=True).start()

    async def _ainvoke(self, kwargs: dict[str, Any]) -> Any:
        """Call the function from an async run, within ``timeout``."""
        if self.timeout is None:
            output = self.func(**kwargs)
            if inspect.isawaitable(output):
                output = await output
            return output
        return await self._acall_with_timeout(kwargs)

    def _timed_out(self) -> ToolTimeoutError:
        return ToolTimeoutError(f"Tool {self.name!r} did not finish within {self.timeout:g} s")

    def _require_approval(self, arguments: dict[str, Any], *, context: Any) -> None:
        if not self.requires_approval:
            return
        tool_call_id = _current_tool_call_id.get() or getattr(context, "state", {}).get(
            "current_tool_call_id", self.name
        )
        request = ApprovalRequest(
            request_id=str(tool_call_id),
            tool_name=self.name,
            arguments=arguments,
            reason=self.approval_reason,
        )
        decision = (
            getattr(context, "state", {})
            .get("approval_decisions", {})
            .get(request.request_id)
        )
        policy = getattr(context, "state", {}).get("approval_policy")
        if not isinstance(decision, ApprovalDecision):
            raise ApprovalRequired(request)
        if decision.decision != ApprovalDecisionType.APPROVED:
            raise ApprovalRejected(f"Approval rejected for tool {self.name!r}")
        if not isinstance(policy, ApprovalPolicy) or not policy.verify(
            request, decision
        ):
            raise ApprovalRejected(
                f"Approval could not be verified for tool {self.name!r}"
            )

    def _prepare_arguments(
        self,
        arguments: dict[str, Any] | str,
        *,
        context: Any,
    ) -> dict[str, Any]:
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        kwargs = self._coerce_arguments(arguments)
        enforce_tool_input_guardrails(kwargs, self.input_guardrails, context=context)
        return kwargs

    def _with_context(self, kwargs: dict[str, Any], *, context: Any) -> dict[str, Any]:
        """Add the run context the function asks for. Only after approval: an approval
        request (and the checkpoint built from it) holds the model's arguments alone."""
        injected = {name: context for name in ("context", "ctx") if name in self.signature.parameters}
        return {**kwargs, **injected} if injected else kwargs

    def _coerce_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        expected = {
            name
            for name in self.signature.parameters
            if name not in ("self", "context", "ctx")
        }
        unexpected = set(arguments) - expected
        if unexpected:
            raise ToolValidationError(
                f"Unexpected tool arguments: {', '.join(sorted(unexpected))}"
            )
        kwargs: dict[str, Any] = {}
        for name, parameter in self.signature.parameters.items():
            if name in ("self", "context", "ctx"):
                continue
            if name not in arguments:
                if parameter.default is inspect.Signature.empty:
                    raise ToolValidationError(f"Missing tool argument: {name}")
                kwargs[name] = parameter.default
                continue
            annotation = self.type_hints.get(name, parameter.annotation)
            if (
                arguments[name] is None
                and parameter.default is not inspect.Signature.empty
                and not _accepts_none(annotation)
            ):
                kwargs[name] = parameter.default
                continue
            kwargs[name] = _coerce(arguments[name], annotation)
        return kwargs


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    input_guardrails: list[ToolInputGuardrail] | None = None,
    output_guardrails: list[ToolOutputGuardrail] | None = None,
    requires_approval: bool = False,
    approval_reason: str | None = None,
    timeout: float | None = None,
):
    def decorator(inner: Callable[..., Any]) -> Tool:
        return Tool(
            inner,
            name=name,
            description=description,
            input_guardrails=input_guardrails,
            output_guardrails=output_guardrails,
            requires_approval=requires_approval,
            approval_reason=approval_reason,
            timeout=timeout,
        )

    if func is None:
        return decorator
    return decorator(func)


def as_tool(value: Tool | Callable[..., Any]) -> Tool:
    if isinstance(value, Tool):
        return value
    return Tool(value)


def _coerce(value: Any, annotation: Any) -> Any:
    if annotation is inspect.Signature.empty or annotation is Any or value is None:
        return value
    try:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            return validate_tool_args(value, annotation)
        if annotation in (str, int, float, bool):
            return annotation(value)
        return value
    except Exception as exc:
        raise ToolValidationError(str(exc)) from exc


def _accepts_none(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return origin in (Union, types.UnionType) and type(None) in get_args(annotation)
