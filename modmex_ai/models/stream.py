from __future__ import annotations

from enum import Enum
from typing import Any

from modmex import BaseModel

from modmex_ai.models.response import ModelResponse, ToolCall


class ModelStreamEventType(str, Enum):
    TEXT_DELTA = "text_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    # Thinking text the provider returned (in ``text_delta``): never part of the
    # answer. With Anthropic ``thinking_display="updates"`` it is the short
    # progress notes the model writes between tool calls.
    THINKING_DELTA = "thinking_delta"
    COMPLETED = "completed"


class ModelStreamEvent(BaseModel):
    """Provider-neutral incremental output from a model request."""

    type: ModelStreamEventType
    text_delta: str | None = None
    tool_call: ToolCall | None = None
    response: ModelResponse | None = None
    raw: Any = None

    @classmethod
    def completed(cls, response: ModelResponse) -> "ModelStreamEvent":
        return cls(type=ModelStreamEventType.COMPLETED, response=response)
