from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from modmex_ai.budget import remaining_seconds
from modmex_ai.schemas import dumps
from typing import TYPE_CHECKING, Any

from modmex_ai.agents.context import RunContext
from modmex_ai.agents.handoff import find_handoff
from modmex_ai.agents.result import AgentResult
from modmex_ai.errors import MaxToolCallsExceeded, UnknownToolError
from modmex_ai.messages import Message
from modmex_ai.models import (
    ModelClient,
    ModelRequest,
    ModelResponse,
    ProviderState,
    ToolCall,
    Usage,
)
from modmex_ai.models.usage import model_key
from modmex_ai.sessions import SessionItem
from modmex_ai.tools import ToolExecutor, ToolResult

if TYPE_CHECKING:
    from modmex_ai.agents.agent import Agent


@dataclass
class AgentExecutionStep:
    """The next action requested by the provider-neutral agent state machine."""

    result: AgentResult | None = None
    tool_calls: list[ToolCall] | None = None
    # Why an output guardrail rejected the answer, when it is being retried.
    rejected: str | None = None


class AgentExecution:
    """Shared Agent state machine; sync and async drivers supply I/O only."""

    def __init__(
        self,
        *,
        agent: Agent,
        model: ModelClient,
        input: Any,
        context: RunContext,
        provider_state: ProviderState | None,
        run_output_guardrails: bool,
    ) -> None:
        self.agent = agent
        self.model = model
        self.context = context
        self.run_output_guardrails = run_output_guardrails
        self.messages = agent._initial_messages(
            input,
            include_output_schema_prompt=not self.model.profile.supports_structured_output,
        )
        self.executor = ToolExecutor(agent.tools, error_policy=agent.tool_error_policy)
        self.tool_schemas = [*self.executor.schemas(), *agent._handoff_schemas()]
        names = [schema["name"] for schema in self.tool_schemas]
        if len(set(names)) != len(names) or len(self.executor.tools) != len(
            agent.tools
        ):
            raise ValueError("Registered tools and handoffs must have unique names")
        if self.tool_schemas and not self.model.profile.supports_tools:
            raise ValueError(
                f"Agent {agent.name!r} has tools or handoffs but model "
                f"{getattr(self.model, 'name', self.model)!r} does not support tools"
            )
        self.output_schema = agent._output_schema()
        self.tool_call_count = 0
        self.output_guardrail_retry_count = 0
        self.usage = Usage()
        self.generated_items: list[SessionItem] = []
        self.provider_state = provider_state
        if provider_state is not None:
            provider_state.resolved_mode
        self.pending_messages = list(self.messages)

    def next_request(self) -> ModelRequest:
        remaining_seconds()
        self._model_started = perf_counter()
        self._first_fragment = False
        self._first_token = False
        names = [schema["name"] for schema in self.tool_schemas]
        selected = (
            self.agent.tool_selector(self.context, list(names))
            if self.agent.tool_selector
            else names
        )
        if not isinstance(selected, (list, tuple)) or any(
            not isinstance(name, str) for name in selected
        ):
            raise ValueError("tool_selector must return tool names")
        if len(set(selected)) != len(selected) or not set(selected).issubset(names):
            raise ValueError("tool_selector returned duplicate or unregistered names")
        self.available_names = set(selected)
        self.executor.available = self.available_names
        schemas = [
            schema
            for schema in self.tool_schemas
            if schema["name"] in self.available_names
        ]
        messages = list(self.messages)
        if self.provider_state and self.provider_state.has_remote_state:
            instructions = [
                item
                for item in self.messages
                if getattr(item, "role", None) in {"system", "developer"}
            ]
            messages = [
                *instructions,
                *[
                    item
                    for item in self.pending_messages
                    if getattr(item, "role", None) not in {"system", "developer"}
                ],
            ]
        self.context.trace.add(
            "model_request",
            self.agent.name,
            tools=[tool["name"] for tool in schemas],
            message_count=len(messages),
            context_bytes=len(dumps(messages).encode("utf-8")),
            tool_schema_bytes=len(dumps(schemas).encode("utf-8")),
        )
        return ModelRequest(
            messages=messages,
            tools=schemas,
            output_schema=self.output_schema,
            output_strict=self.agent.output_strict,
            settings=self.agent.settings,
            provider_state=self.provider_state,
        )

    @contextmanager
    def model_call(self):
        try:
            yield
        except BaseException as error:
            self.context.trace.add(
                "model_error",
                self.agent.name,
                error_type=type(error).__name__,
                duration_ms=(perf_counter() - self._model_started) * 1000,
            )
            raise

    def observe_text(self) -> None:
        if not self._first_token:
            self._first_token = True
            self.context.trace.add(
                "model_first_token",
                self.agent.name,
                duration_ms=(perf_counter() - self._model_started) * 1000,
            )

    def observe_fragment(self) -> None:
        if not self._first_fragment:
            self._first_fragment = True
            self.context.trace.add(
                "model_first_fragment",
                self.agent.name,
                duration_ms=(perf_counter() - self._model_started) * 1000,
            )

    def accept_response(self, response: ModelResponse) -> AgentExecutionStep:
        remaining_seconds()
        explicit_mode = self.provider_state.mode if self.provider_state else None
        if (
            self.provider_state
            and self.provider_state.resolved_mode == "response_chain"
            and response.provider_state is None
        ):
            raise ValueError(
                "Response chain requires a continuation state from the model"
            )
        if explicit_mode != "stateless" and response.provider_state is not None:
            incoming = response.provider_state
            incoming.resolved_mode
            if (
                self.provider_state
                and self.provider_state.resolved_mode == "conversation"
            ):
                if (
                    incoming.conversation_id
                    and incoming.conversation_id != self.provider_state.conversation_id
                ):
                    raise ValueError(
                        "Provider changed conversation_id during execution"
                    )
                # Some providers omit conversation in their response; retain the selected conversation.
            elif explicit_mode == "response_chain" and incoming.conversation_id:
                raise ValueError("Provider changed remote state mode")
            else:
                self.provider_state = incoming
        if self.provider_state and self.provider_state.has_remote_state:
            self.pending_messages.clear()
        self.usage.add(response.usage, model=model_key(response.provider, response.model))
        self.context.trace.add(
            "model_response",
            self.agent.name,
            request_id=response.request_id,
            duration_ms=(perf_counter() - self._model_started) * 1000,
            tool_calls=[call.name for call in response.tool_calls],
            usage=response.usage,
        )
        if response.compaction_count:
            self.context.trace.add(
                "provider_compaction",
                self.agent.name,
                provider=response.provider,
                count=response.compaction_count,
                request_id=response.request_id,
                usage=response.usage,
            )
        if response.tool_calls:
            return self._tool_step(response.tool_calls)

        output = self.agent._parse_output(response.output_text)
        before_guardrail = len(self.messages)
        rejected = self.run_output_guardrails and self.agent._should_retry_output(
            output=output,
            response_text=response.output_text,
            messages=self.messages,
            context=self.context,
            retry_count=self.output_guardrail_retry_count,
        )
        if rejected:
            self.output_guardrail_retry_count += 1
            self.pending_messages.extend(
                item
                for item in self.messages[before_guardrail:]
                if getattr(item, "role", None) != "assistant"
            )
            return AgentExecutionStep(rejected=rejected)
        return AgentExecutionStep(result=self._result(output=output))

    def begin_tool_call(self, tool_call: ToolCall) -> None:
        item = SessionItem(
            type="function_call",
            tool_call_id=tool_call.tool_call_id,
            name=tool_call.name,
            arguments=tool_call.arguments,
            provider_data=tool_call.provider_data,
        )
        self.generated_items.append(item)
        self.context.state["__modmex_ai_approval_checkpoint"] = {
            "provider_state": self.provider_state,
            "items": list(self.messages) + [item],
            "pending": list(self.pending_messages)
            if self.provider_state and self.provider_state.has_remote_state
            else [],
        }
        self.messages.append(item)

    def accept_tool_result(self, result: ToolResult) -> None:
        item = SessionItem(
            type="function_call_output",
            tool_call_id=result.tool_call_id,
            name=result.name,
            output=result.output,
        )
        self.generated_items.append(item)
        nested_usage = self.context.state.pop("__modmex_ai_nested_usage", None)
        if nested_usage:
            self.usage.add(nested_usage)
        self.context.trace.add(
            "tool_call", result.name, tool_call_id=result.tool_call_id
        )
        self.messages.append(item)
        self.pending_messages.append(item)

    def _tool_step(self, tool_calls: list[ToolCall]) -> AgentExecutionStep:
        if len({call.tool_call_id for call in tool_calls}) != len(tool_calls):
            raise ValueError("Duplicate tool call IDs in model response")
        unavailable = [
            call.name for call in tool_calls if call.name not in self.available_names
        ]
        # With "return_error" such a call reaches the executor, which answers
        # unknown_tool instead of running it, and the model can pick again.
        if unavailable and self.agent.tool_error_policy == "raise":
            raise UnknownToolError(
                "Model requested a tool not available for this inference"
            )
        handoff_calls = [
            call
            for call in tool_calls
            if call.name in self.available_names
            and find_handoff(call, self.agent.handoffs)
        ]
        if handoff_calls and len(tool_calls) != 1:
            raise ValueError("A handoff must be the sole tool call in a model response")
        if len(tool_calls) > 1 and any(
            self.executor.tools.get(call.name)
            and self.executor.tools[call.name].requires_approval
            for call in tool_calls
        ):
            raise ValueError("Approval-required tools must be requested one at a time")
        self.tool_call_count += len(tool_calls)
        if self.tool_call_count > self.agent.max_tool_calls:
            # With "return_error" the model hears it once and can still answer; insisting ends the run.
            insists = self.executor.spent
            if insists or handoff_calls or self.agent.tool_error_policy == "raise":
                raise MaxToolCallsExceeded(
                    f"Agent {self.agent.name!r} exceeded max_tool_calls"
                )
            self.executor.spent = True
        for tool_call in handoff_calls:
            handoff = find_handoff(tool_call, self.agent.handoffs)
            if (
                handoff.input_filter is not None
                and self.provider_state
                and self.provider_state.has_remote_state
            ):
                raise ValueError(
                    "Remote handoffs cannot apply local history filters; use stateless mode"
                )
            handoff_input = handoff.invoke(self.context, tool_call.arguments)
            self.generated_items.extend(
                [
                    SessionItem(
                        type="handoff_call",
                        tool_call_id=tool_call.tool_call_id,
                        name=handoff.name,
                        arguments=tool_call.arguments,
                        provider_data=tool_call.provider_data,
                    ),
                    SessionItem(
                        type="handoff_call_output",
                        tool_call_id=tool_call.tool_call_id,
                        name=handoff.name,
                        output={"transferred": True},
                    ),
                ]
            )
            self.context.trace.add(
                "handoff_call",
                handoff.name,
                tool_call_id=tool_call.tool_call_id,
                to=handoff.agent,
            )
            return AgentExecutionStep(
                result=AgentResult(
                    output=None,
                    agent=self.agent.name,
                    handoff_target=handoff.agent,
                    handoff_name=handoff.name,
                    handoff_input=handoff_input,
                    usage=self.usage,
                    items=self.generated_items,
                    provider_state=self.provider_state,
                    trace=self.context.trace,
                )
            )
        return AgentExecutionStep(tool_calls=tool_calls)

    def _result(self, *, output: Any) -> AgentResult:
        return AgentResult(
            output=output,
            agent=self.agent.name,
            usage=self.usage,
            items=self.generated_items,
            trace=self.context.trace,
            provider_state=self.provider_state,
        )
