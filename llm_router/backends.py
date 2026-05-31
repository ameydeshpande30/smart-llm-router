"""Provider call wrappers around litellm.completion / acompletion.

The router is a *passthrough* for the chat payload only: we forward `messages`,
`system`, `tools`, and standard OpenAI-style generation params. We deliberately
DO NOT forward arbitrary kwargs because the LiteLLM proxy / Anthropic adapter
inject internal objects (e.g. `model_response`, `logging_obj`) into kwargs that
break upstream JSON serialization.
"""

from __future__ import annotations

from typing import Any, Literal

import litellm

from llm_router.settings import settings

Backend = Literal["lower", "higher"]

# Standard OpenAI / LiteLLM completion params we are willing to forward.
# Anything else is dropped to avoid leaking proxy-internal objects.
_FORWARD_KEYS: frozenset[str] = frozenset(
    {
        "messages",
        "system",
        "temperature",
        "top_p",
        "top_k",
        "n",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "seed",
        "user",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "reasoning_effort",
        "modalities",
        "prediction",
    }
)


def model_name(backend: Backend) -> str:
    return settings.higher_model if backend == "higher" else settings.lower_model


def _backend_overrides(backend: Backend) -> dict[str, Any]:
    if backend == "higher":
        return {
            "model": settings.higher_model,
            "api_key": settings.higher_api_key,
            "api_base": settings.higher_base_url,
        }
    return {
        "model": settings.lower_model,
        "api_key": settings.lower_api_key,
        "api_base": settings.lower_base_url,
    }


def _build_params(backend: Backend, kwargs: dict[str, Any]) -> dict[str, Any]:
    forwarded = {
        k: v for k, v in kwargs.items() if k in _FORWARD_KEYS and v is not None
    }
    forwarded.update(_backend_overrides(backend))
    forwarded.setdefault("messages", [{"role": "user", "content": "Hello"}])
    return forwarded


def call(backend: Backend, **kwargs: Any):
    return litellm.completion(**_build_params(backend, kwargs))


async def acall(backend: Backend, **kwargs: Any):
    return await litellm.acompletion(**_build_params(backend, kwargs))


