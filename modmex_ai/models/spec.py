"""Pick a model by name instead of by class.

``model_from("anthropic:claude-sonnet-5-5")`` returns the provider's client;
several names separated by commas (``"anthropic:claude-sonnet-5-5,openai:gpt-5.6-terra"``)
return a :class:`FallbackModel` that tries them in order. Keys come from each
provider's usual environment variable, so switching provider is a config change.
"""

from __future__ import annotations

import os
from typing import Any

from modmex_ai.models.base import ModelClient
from modmex_ai.models.fallback import FallbackModel

#: Providers whose key lives in an environment variable. A provider without its key is
#: left out of a fallback list (another one answers); alone, its client reports it on use.
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
PROVIDERS = ("openai", "anthropic", "bedrock")


def parse(spec: str) -> list[tuple[str, str]]:
    """``"provider:model, provider:model"`` → ``[(provider, model), ...]``."""
    pairs = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        provider, sep, model = item.partition(":")
        provider, model = provider.strip().lower(), model.strip()
        if not sep or not provider or not model:
            raise ValueError(f"Use provider:model, got {item!r}")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}")
        pairs.append((provider, model))
    if not pairs:
        raise ValueError("No model given; use provider:model")
    return pairs


def model_from(
    spec: str,
    *,
    retries: int | None = None,
    attempt_timeout: float | None = None,
    **options: Any,
) -> ModelClient:
    """The model client for ``spec``; ``options`` (http_client, base_url…) go to each client.

    ``retries`` sets how many times each client retries a failed request on its
    own transport (in a fallback list, ``retries=0`` or ``1`` hands a failing
    provider's work to the next one sooner). ``attempt_timeout`` caps each model's
    request timeout in a fallback list (see :class:`FallbackModel`).
    """
    pairs = parse(spec)
    if len(pairs) > 1:
        available = [pair for pair in pairs if has_key(pair[0])]
        pairs = available or pairs
    models = [_client(provider, model, options) for provider, model in pairs]
    if retries is not None:
        if not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a non-negative integer")
        for model in models:
            _limit_retries(model, retries)
    if len(models) == 1:
        return models[0]
    return FallbackModel(models, name=spec, attempt_timeout=attempt_timeout)


def has_key(provider: str) -> bool:
    """Whether ``provider`` can authenticate from the environment (Bedrock always can)."""
    return not KEYS.get(provider) or bool(os.environ.get(KEYS[provider]))


def _limit_retries(model: ModelClient, retries: int) -> None:
    # Only the transports the client created: one passed in keeps its own policy.
    for name in ("http_client", "async_http_client"):
        if name == "http_client" and not getattr(model, "_owns_http_client", False):
            continue
        if name == "async_http_client" and not getattr(model, "_owns_async_http_client", False):
            continue
        transport = getattr(model, name, None)
        retry = getattr(transport, "retry", None)
        if retry is not None:
            retry.attempts = retries


def _client(provider: str, model: str, options: dict[str, Any]) -> ModelClient:
    if provider == "openai":
        from modmex_ai.providers.openai import OpenAIResponsesModel

        return OpenAIResponsesModel(model, **{"api_key": os.environ.get("OPENAI_API_KEY"), **options})
    if provider == "anthropic":
        from modmex_ai.providers.anthropic import AnthropicMessagesModel

        return AnthropicMessagesModel(model, **options)
    from modmex_ai.providers.bedrock import BedrockConverseModel

    return BedrockConverseModel(model, **options)
