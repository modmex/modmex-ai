from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from modmex_ai.errors import RunTimeoutError
from modmex_ai.models.base import ModelClient
from modmex_ai.models.profile import ModelProfile
from modmex_ai.models.request import ModelRequest
from modmex_ai.models.response import ModelResponse
from modmex_ai.models.settings import ModelSettings
from modmex_ai.models.stream import ModelStreamEventType

logger = logging.getLogger(__name__)

# Errors that mean "stop", not "try the next model": the execution budget is spent,
# or the code itself is wrong (another model would hide the bug, not fix it).
_NO_FALLBACK = (RunTimeoutError, TypeError, AttributeError, NameError, AssertionError)


class FallbackModel(ModelClient):
    """Try models in order until one succeeds.

    A model that raises, or answers with neither text nor a tool call, hands the
    request to the next one; the last model's empty answer is returned as is.
    ``attempt_timeout`` caps each model's own request timeout, so a model that
    hangs leaves time for the next one.

    Streaming falls back only while the failing model has not emitted anything;
    once output has reached the caller, switching models would duplicate or
    contradict it, so the error is raised. The profile is the intersection of
    the models' profiles, because any of them may end up answering.
    """

    def __init__(
        self,
        models: Iterable[ModelClient],
        *,
        name: str = "fallback",
        attempt_timeout: float | None = None,
    ) -> None:
        self.models = list(models)
        if not self.models:
            raise ValueError("FallbackModel requires at least one model")
        if attempt_timeout is not None and attempt_timeout <= 0:
            raise ValueError("attempt_timeout must be positive")
        self.name = name
        self.attempt_timeout = attempt_timeout
        self.profile = _shared_profile(self.models)

    def complete(self, request: ModelRequest) -> ModelResponse:
        request = self._attempt(request)
        last_error: Exception | None = None
        for index, model in enumerate(self.models):
            try:
                response = model.complete(request)
            except _NO_FALLBACK:
                raise
            except Exception as exc:
                last_error = exc
                _log_failure(model, exc)
                continue
            if self._covered(index, model, response):
                continue
            return response
        assert last_error is not None
        raise last_error

    async def acomplete(self, request: ModelRequest) -> ModelResponse:
        import asyncio

        request = self._attempt(request)
        last_error: Exception | None = None
        for index, model in enumerate(self.models):
            try:
                acomplete = getattr(model, "acomplete", None)
                if callable(acomplete):
                    response = await acomplete(request)
                else:
                    response = await asyncio.to_thread(model.complete, request)
            except _NO_FALLBACK:
                raise
            except Exception as exc:
                last_error = exc
                _log_failure(model, exc)
                continue
            if self._covered(index, model, response):
                continue
            return response
        assert last_error is not None
        raise last_error

    def stream(self, request: ModelRequest):
        request = self._attempt(request)
        last_error: Exception | None = None
        for index, model in enumerate(self.models):
            emitted = False
            try:
                for event in model.stream(request):
                    # A completed empty answer that nothing preceded can still go to the next model.
                    if not emitted and self._covered(index, model, _completed(event)):
                        break
                    emitted = True
                    yield event
                else:
                    return
            except _NO_FALLBACK:
                raise
            except Exception as exc:
                if emitted:
                    raise
                last_error = exc
                _log_failure(model, exc)
        assert last_error is not None
        raise last_error

    async def astream(self, request: ModelRequest):
        request = self._attempt(request)
        last_error: Exception | None = None
        for index, model in enumerate(self.models):
            emitted = False
            covered = False
            try:
                async for event in _astream(model, request):
                    if not emitted and self._covered(index, model, _completed(event)):
                        covered = True
                        break
                    emitted = True
                    yield event
                if not covered:
                    return
            except _NO_FALLBACK:
                raise
            except Exception as exc:
                if emitted:
                    raise
                last_error = exc
                _log_failure(model, exc)
        assert last_error is not None
        raise last_error

    def _attempt(self, request: ModelRequest) -> ModelRequest:
        """The request each model gets: its timeout capped at attempt_timeout."""
        if self.attempt_timeout is None:
            return request
        settings = request.settings or ModelSettings()
        if settings.timeout is not None and settings.timeout <= self.attempt_timeout:
            return request
        return replace(request, settings=replace(settings, timeout=self.attempt_timeout))

    def _covered(self, index: int, model: ModelClient, response: ModelResponse | None) -> bool:
        """True when ``response`` is empty and a later model can still answer."""
        if response is None or index == len(self.models) - 1 or not _empty(response):
            return False
        logger.warning("model %s answered nothing, trying the next one", getattr(model, "model", model))
        return True


def _empty(response: ModelResponse) -> bool:
    return not (response.output_text or "").strip() and not response.tool_calls


def _completed(event: Any) -> ModelResponse | None:
    """The response a stream event completes with (FakeModel streams a bare response)."""
    if isinstance(event, ModelResponse):
        return event
    return getattr(event, "response", None) if getattr(event, "type", None) == ModelStreamEventType.COMPLETED else None


def _log_failure(model: ModelClient, error: Exception) -> None:
    """Without this a model that never answers goes unnoticed: the next one covers for it."""
    logger.warning(
        "model %s failed, trying the next one: %s", getattr(model, "model", model), error
    )


async def _astream(model: ModelClient, request: ModelRequest):
    astream = getattr(model, "astream", None)
    if callable(astream):
        async for event in astream(request):
            yield event
        return
    import asyncio

    iterator = iter(model.stream(request))
    sentinel: Any = object()
    while True:
        event = await asyncio.to_thread(next, iterator, sentinel)
        if event is sentinel:
            return
        yield event


def _shared_profile(models: list[ModelClient]) -> ModelProfile:
    profiles = [getattr(model, "profile", None) or ModelProfile() for model in models]
    structured = all(profile.supports_structured_output for profile in profiles)
    modes = {profile.tool_schema_mode for profile in profiles}
    return ModelProfile(
        supports_tools=all(profile.supports_tools for profile in profiles),
        supports_parallel_tool_calls=all(
            profile.supports_parallel_tool_calls for profile in profiles
        ),
        supports_structured_output=structured,
        supports_system_messages=all(
            profile.supports_system_messages for profile in profiles
        ),
        tool_schema_mode=modes.pop() if len(modes) == 1 else "json_schema",
        output_mode=(
            profiles[0].output_mode
            if structured and len({p.output_mode for p in profiles}) == 1
            else "prompted_json"
        ),
    )
