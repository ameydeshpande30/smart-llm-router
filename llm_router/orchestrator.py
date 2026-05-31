"""Route a request to the chosen backend and record telemetry."""

from __future__ import annotations

import time
from typing import Any

from llm_router.backends import acall, call, model_name
from llm_router.decision import choose_backend
from llm_router.logs import log_route
from llm_router.usage import estimate_cost, extract_usage


def _log_success(
    *,
    backend: str,
    model: str,
    decider_model: str,
    user_input: str,
    started_at: float,
    response: Any,
) -> None:
    usage = extract_usage(response)
    log_route(
        backend=backend,
        model=model,
        decider_model=decider_model,
        user_input=user_input,
        response_time_ms=(time.perf_counter() - started_at) * 1000,
        status="success",
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["total_tokens"],
        cost_usd=estimate_cost(response, model),
    )


def _log_error(
    *,
    backend: str,
    model: str,
    decider_model: str,
    user_input: str,
    started_at: float,
    exc: BaseException,
) -> None:
    log_route(
        backend=backend,
        model=model,
        decider_model=decider_model,
        user_input=user_input,
        response_time_ms=(time.perf_counter() - started_at) * 1000,
        status="error",
        error=str(exc),
    )


def generate_response(user_input: str, **kwargs: Any):
    backend, decider_model = choose_backend(user_input)
    model = model_name(backend)
    started_at = time.perf_counter()
    try:
        response = call(backend, **kwargs)
    except Exception as exc:
        _log_error(
            backend=backend,
            model=model,
            decider_model=decider_model,
            user_input=user_input,
            started_at=started_at,
            exc=exc,
        )
        raise
    _log_success(
        backend=backend,
        model=model,
        decider_model=decider_model,
        user_input=user_input,
        started_at=started_at,
        response=response,
    )
    return response


async def agenerate_response(user_input: str, **kwargs: Any):
    backend, decider_model = choose_backend(user_input)
    model = model_name(backend)
    started_at = time.perf_counter()
    try:
        response = await acall(backend, **kwargs)
    except Exception as exc:
        _log_error(
            backend=backend,
            model=model,
            decider_model=decider_model,
            user_input=user_input,
            started_at=started_at,
            exc=exc,
        )
        raise
    _log_success(
        backend=backend,
        model=model,
        decider_model=decider_model,
        user_input=user_input,
        started_at=started_at,
        response=response,
    )
    return response

