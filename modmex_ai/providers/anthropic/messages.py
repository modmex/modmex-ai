from __future__ import annotations

import json
import os
from typing import Any

from modmex_ai.errors import ProviderError
from modmex_ai.http import AsyncHttpClient, HttpClient, RetryConfig
from modmex_ai.models import ModelRequest, ModelResponse
from modmex_ai.providers.anthropic.mapper import (
    beta_headers,
    binding_digest,
    from_messages_payload,
    messages_stream_events,
    messages_stream_events_async,
    output_schema_told,
    to_messages_payload,
)
from modmex_ai.providers.anthropic.profile import ANTHROPIC_MESSAGES_PROFILE
from modmex_ai.providers.http_model import HttpModel


API_VERSION = "2026-10-21"
# Anthropic signals temporary overload with 529 in addition to the usual codes.
RETRY_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}
# Thinking models can take minutes per request; bounded_timeout still caps every
# request at the remaining Lambda/execution budget.
DEFAULT_TIMEOUT_SECONDS = 300.0


def default_retry() -> RetryConfig:
    return RetryConfig(status_codes=set(RETRY_STATUS_CODES))


class AnthropicMessagesModel(HttpModel):
    """Claude via ``POST /v1/messages`` using the built-in zero-dependency transport.

    ``api_key`` falls back to the ``ANTHROPIC_API_KEY`` environment variable.
    """

    path = "/messages"
    default_timeout = DEFAULT_TIMEOUT_SECONDS

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        http_client: HttpClient | None = None,
        async_http_client: AsyncHttpClient | None = None,
        auth: Any = None,
        api_version: str = API_VERSION,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            model,
            base_url=base_url,
            http_client=http_client,
            async_http_client=async_http_client,
            auth=auth,
        )
        # With a request signer (e.g. AwsSigV4 for Bedrock) never pick up an
        # Anthropic key from the environment and send it to another service.
        env_key = None if auth is not None else os.environ.get("ANTHROPIC_API_KEY")
        self.api_key = api_key if api_key is not None else env_key
        self.api_version = api_version
        self.default_headers = dict(default_headers or {})
        self.profile = ANTHROPIC_MESSAGES_PROFILE
        self._too_complex: set[str] = set()

    def default_retry(self) -> RetryConfig:
        return default_retry()

    def _headers(self, request: ModelRequest) -> dict[str, str]:
        headers = {"anthropic-version": self.api_version, **self.default_headers}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        betas = beta_headers(request)
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        return headers

    def _payload(self, request: ModelRequest, *, stream: bool) -> dict[str, Any]:
        payload = to_messages_payload(
            request,
            self.model,
            stream=stream,
            compiled=not self._too_complex or _schemas_key(request) not in self._too_complex,
        )
        if "bedrock" in self.base_url:
            _check_bedrock_support(payload)
        return payload

    # The published limits don't tell every schema the API refuses to compile ("Schema is too
    # complex"): that request goes again with its schemas uncompiled, and so do the next ones alike.

    def complete(self, request: ModelRequest) -> ModelResponse:
        try:
            return super().complete(request)
        except ProviderError as error:
            if not self._refused_schema(request, error):
                raise
        return super().complete(request)

    async def acomplete(self, request: ModelRequest) -> ModelResponse:
        try:
            return await super().acomplete(request)
        except ProviderError as error:
            if not self._refused_schema(request, error):
                raise
        return await super().acomplete(request)

    def stream(self, request: ModelRequest):
        try:
            yield from super().stream(request)
            return
        except ProviderError as error:
            if not self._refused_schema(request, error):
                raise
        yield from super().stream(request)

    async def astream(self, request: ModelRequest):
        try:
            async for event in super().astream(request):
                yield event
            return
        except ProviderError as error:
            if not self._refused_schema(request, error):
                raise
        async for event in super().astream(request):
            yield event

    def _refused_schema(self, request: ModelRequest, error: ProviderError) -> bool:
        """Whether to send it again, uncompiled; a refusal comes before any output."""
        key = _schemas_key(request)
        if error.status_code != 400 or "too complex" not in str(error).lower():
            return False
        if key in self._too_complex:
            return False
        self._too_complex.add(key)
        return True

    def _parse(self, body, *, headers, status_code, payload) -> ModelResponse:
        return from_messages_payload(
            body,
            headers=headers,
            status_code=status_code,
            model=self.model,
            binding=binding_digest(payload),
            schema_told=output_schema_told(payload),
        )

    def _events(self, payloads, *, payload):
        return messages_stream_events(
            payloads,
            headers={},
            status_code=200,
            model=self.model,
            binding=binding_digest(payload),
        )

    def _aevents(self, payloads, *, payload):
        return messages_stream_events_async(
            payloads,
            headers={},
            status_code=200,
            model=self.model,
            binding=binding_digest(payload),
        )


def _schemas_key(request: ModelRequest) -> str:
    tools = [(tool.get("name"), tool.get("parameters")) for tool in request.tools or []]
    return json.dumps([request.output_schema, tools], sort_keys=True, default=str)


def _check_bedrock_support(payload: dict[str, Any]) -> None:
    """Fail early on features Claude in Amazon Bedrock does not offer."""
    if "fallbacks" in payload:
        raise ValueError(
            "Server-side fallbacks are not available on Amazon Bedrock; "
            "wrap the models in FallbackModel instead"
        )
    for message in payload.get("messages", []):
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            source = block.get("source") if isinstance(block, dict) else None
            if isinstance(source, dict) and source.get("type") in {"url", "file"}:
                raise ValueError(
                    "Amazon Bedrock does not fetch URLs or Files API ids; "
                    "pass images and documents as bytes"
                )
