"""Decide which backend should handle a given user request.

Three-stage pipeline:
    1. Fast regex/keyword heuristic.
    2. Local "decider" LLM classifier (LOW vs HIGH).
    3. Bias-driven fallback.
"""

from __future__ import annotations

import logging
import re

import litellm

from llm_router.backends import Backend
from llm_router.settings import settings

logger = logging.getLogger(__name__)


_CODE_PATTERN = re.compile(
    r"```|def \w+\(|class \w+|import \w+|SELECT .+ FROM|<\w+>.*</\w+>",
    re.IGNORECASE,
)

_COMPLEX_KEYWORDS: tuple[str, ...] = (
    "architect", "architecture", "design", "refactor", "debug", "trace",
    "stack trace", "exception", "optimi", "analy", "review", "explain why",
    "compare", "trade-off", "tradeoff", "rationale", "step by step",
    "prove", "derive", "algorithm", "complexity", "benchmark", "policy",
    "security", "threat model",
)

_TRIVIAL_KEYWORDS: tuple[str, ...] = (
    "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "yes", "no",
    "what time", "what date", "what is the capital", "translate",
)

_DECIDER_PROMPT = (
    "You are a routing classifier for an LLM gateway. Pick the cheapest model that can handle the request.\n"
    "Output exactly one token: LOW (cheap/fast model is enough) or HIGH (needs a smart/slow model). No other text.\n\n"
    "Examples:\n"
    "Request: what is the capital of France\nRoute: LOW\n\n"
    "Request: summarize this email in one sentence\nRoute: LOW\n\n"
    "Request: write a python function to compute fibonacci\nRoute: LOW\n\n"
    "Request: design a sharded multi-region cache with consistent hashing and failover\nRoute: HIGH\n\n"
    "Request: review this code for race conditions and suggest a fix\nRoute: HIGH\n\n"
    "Request: prove that quicksort has average O(n log n) complexity\nRoute: HIGH\n"
)


def _heuristic(user_input: str) -> tuple[Backend, str] | None:
    """Fast pre-filter. Returns (backend, label) when confident, else None."""
    text = user_input.strip()
    length = len(text)
    lowered = text.lower()

    if _CODE_PATTERN.search(text):
        return "higher", "heuristic-code"

    if length >= settings.long_char_threshold:
        return "higher", "heuristic-long"

    if length <= settings.short_char_threshold:
        if any(lowered.startswith(t) or lowered == t for t in _TRIVIAL_KEYWORDS):
            return "lower", "heuristic-trivial"
        if not any(kw in lowered for kw in _COMPLEX_KEYWORDS):
            return "lower", "heuristic-short"

    if any(kw in lowered for kw in _COMPLEX_KEYWORDS):
        return "higher", "heuristic-keyword"

    return None


def _apply_bias(decision: tuple[Backend, str]) -> tuple[Backend, str]:
    """Adjust a confident heuristic decision based on configured bias.

    Strong signals (code, long, trivial) are always respected; only weak ones
    (single-keyword escalation / short de-escalation) can be overridden.
    """
    backend, label = decision
    if settings.bias == "low" and label == "heuristic-keyword":
        return "lower", f"{label}+bias-low"
    if settings.bias == "high" and label == "heuristic-short":
        return "higher", f"{label}+bias-high"
    return decision


def _ask_decider(user_input: str) -> str | None:
    """Call the local decider model. Returns 'LOW', 'HIGH', or None."""
    try:
        response = litellm.completion(
            model=settings.decider_model,
            api_base=settings.decider_base_url,
            messages=[
                {"role": "user", "content": f"{_DECIDER_PROMPT}\nRequest: {user_input}\nRoute:"},
            ],
            temperature=0,
            max_tokens=4,
        )
        raw = (response.choices[0].message.content or "").strip().upper()
    except Exception as exc:  # noqa: BLE001 - decider is best-effort
        logger.warning("Decider model %s failed: %s", settings.decider_model, exc)
        return None

    for token in re.findall(r"[A-Z_]+", raw):
        if token in ("HIGH", "CLAUDE_OPUS", "CLAUDE"):
            return "HIGH"
        if token in ("LOW", "GPT_OSS", "OSS", "GPT"):
            return "LOW"
    logger.info("Decider returned ambiguous output: %r", raw)
    return None


def _bias_fallback(user_input: str) -> tuple[Backend, str]:
    if settings.bias == "low":
        return "lower", "fallback-bias-low"
    if settings.bias == "high":
        return "higher", "fallback-bias-high"
    if len(user_input) > settings.short_char_threshold * 4:
        return "higher", "fallback-length"
    return "lower", "fallback-default"


def choose_backend(user_input: str) -> tuple[Backend, str]:
    """Return (backend, decision_label) for the given user input."""
    heuristic = _heuristic(user_input)
    if heuristic is not None:
        return _apply_bias(heuristic)

    decision = _ask_decider(user_input)
    if decision == "HIGH":
        return "higher", settings.decider_model
    if decision == "LOW":
        return "lower", settings.decider_model

    return _bias_fallback(user_input)
