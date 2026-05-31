"""Pull token usage and (best-effort) cost from a litellm response object."""

from __future__ import annotations

import logging
from typing import Any

import litellm

logger = logging.getLogger(__name__)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_usage(response: Any) -> dict[str, int]:
    """Return {'prompt_tokens', 'completion_tokens', 'total_tokens'} (zeros on miss)."""
    usage = _get(response, "usage") or {}
    prompt = int(_get(usage, "prompt_tokens", 0) or 0)
    completion = int(_get(usage, "completion_tokens", 0) or 0)
    total = int(_get(usage, "total_tokens", 0) or 0) or (prompt + completion)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def estimate_cost(response: Any, model: str) -> float | None:
    """Best-effort USD cost via litellm.completion_cost. Returns None if unknown."""
    try:
        cost = litellm.completion_cost(completion_response=response, model=model)
        return float(cost) if cost is not None else None
    except Exception as exc:  # noqa: BLE001 - pricing tables may be missing for some models
        logger.debug("completion_cost failed for %s: %s", model, exc)
        return None
