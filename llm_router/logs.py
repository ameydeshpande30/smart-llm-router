"""In-memory ring buffer of recent router requests."""

from __future__ import annotations

import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any

from llm_router.settings import settings

_store: deque[dict[str, Any]] = deque(maxlen=settings.log_capacity)


def log_route(
    *,
    backend: str,
    model: str,
    decider_model: str,
    user_input: str,
    response_time_ms: float,
    status: str,
    error: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    cost_usd: float | None = None,
) -> str:
    """Record a single routed request and return its request id."""
    request_id = str(uuid.uuid4())
    _store.append(
        {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": backend,
            "model": model,
            "decider_model": decider_model,
            "input_preview": user_input[:200],
            "response_time_ms": round(response_time_ms, 2),
            "status": status,
            "error": error,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost_usd, 6) if isinstance(cost_usd, (int, float)) else None,
        }
    )
    return request_id


def get_records() -> list[dict[str, Any]]:
    return list(_store)

