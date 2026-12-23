from __future__ import annotations

from dataclasses import field
from enum import Enum
from typing import Any

from modmex import BaseModel

from modmex_ai.agents.result import AgentResult
from modmex_ai.models import ToolCall


class MCPProgressEvent(BaseModel):
    """Typed envelope for progress emitted by a remote MCP tool."""

    data: dict[str, Any] = field(default_factory=dict)


class AgentStreamEventType(str, Enum):
    TEXT_DELTA = "text_delta"
    # Thinking text, never part of the answer; with Anthropic
    # thinking_display="updates", the model's progress notes between tool calls.
    THINKING_DELTA = "thinking_delta"
    # A model response ended. data["text"] is the text it streamed and
    # data["final"] says whether that text is the run's answer (True) or
    # narration before a tool call or handoff (False).
    MESSAGE_COMPLETED = "message_completed"
    # A response's streamed text was rejected by an output guardrail or failed
    # output validation: take it back from the screen. data["retrying"] says a
    # corrected answer follows; otherwise the run raises right after.
    OUTPUT_REJECTED = "output_rejected"
    TOOL_CALL_DELTA = "tool_call_delta"
    TOOL_FINISHED = "tool_finished"
    MCP_PROGRESS = "mcp_progress"
    HANDOFF = "handoff"
    COMPLETED = "completed"


class AgentStreamEvent(BaseModel):
    """An incremental event from an Agent, independent of its model provider."""

    type: AgentStreamEventType
    text_delta: str | None = None
    tool_call: ToolCall | None = None
    result: AgentResult | None = None
    mcp_progress: MCPProgressEvent | None = None
    data: dict[str, Any] = field(default_factory=dict)
