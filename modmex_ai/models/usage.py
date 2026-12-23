from __future__ import annotations

from dataclasses import field
from typing import Any

from modmex import BaseModel

_COUNTS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "reasoning_output_tokens",
    "audio_input_tokens",
    "audio_output_tokens",
)


class UsageCounts(BaseModel):
    """The token counts alone: what a model call used, without raw details."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    reasoning_output_tokens: int = 0
    audio_input_tokens: int = 0
    audio_output_tokens: int = 0

    def any(self) -> bool:
        return any(getattr(self, name) for name in _COUNTS)

    def add_counts(self, other: UsageCounts) -> None:
        for name in _COUNTS:
            setattr(self, name, getattr(self, name) + getattr(other, name))


class Usage(UsageCounts):
    """Tokens a model call (or a run, added up) used.

    ``input_tokens`` counts every input token, the cached, the written to the
    cache and the audio ones included; the other input fields say how many of
    them were of each kind, since providers bill them at different prices
    (Anthropic bills a cache write above a plain input token). Likewise
    ``output_tokens`` includes reasoning and audio output.

    ``by_model`` splits a run's usage by the model that answered, keyed
    ``"provider:model"`` (the form ``model_from`` takes): with a FallbackModel a
    run can be served by more than one, and each is priced on its own.
    """

    details: dict[str, Any] = field(default_factory=dict)
    by_model: dict[str, UsageCounts] = field(default_factory=dict)

    def add(self, other: Usage, *, model: str | None = None) -> Usage:
        """Add ``other`` to this usage; ``model`` ("provider:model") names who
        produced it when ``other`` does not already carry its own split."""
        self.add_counts(other)
        self._add_details(other)
        parts = other.by_model or ({model: other} if model and other.any() else {})
        for key, part in parts.items():
            self.by_model.setdefault(key, UsageCounts()).add_counts(part)
        return self

    def counts(self) -> UsageCounts:
        """The numbers alone, without the provider's raw details or the split."""
        return UsageCounts(**{name: getattr(self, name) for name in _COUNTS})

    def copy(self) -> Usage:
        copied = Usage(**{name: getattr(self, name) for name in _COUNTS})
        copied.details = self.details.copy()
        copied.by_model = {
            key: UsageCounts(**{name: getattr(part, name) for name in _COUNTS})
            for key, part in self.by_model.items()
        }
        return copied

    def _add_details(self, other: Usage) -> None:
        if not other.details:
            return
        raw_items = self.details.setdefault("raw_items", [])
        raw = other.details.get("raw", other.details)
        raw_items.append(raw)


def model_key(provider: str | None, model: str | None) -> str | None:
    """``"provider:model"`` for ``Usage.by_model``; None when either is unknown."""
    return f"{provider}:{model}" if provider and model else None
