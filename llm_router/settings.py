"""Centralized, typed configuration sourced from environment variables.

All env access happens here so other modules can stay pure.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

# Load .env once, at import time, before any os.getenv call below.
load_dotenv()

logger = logging.getLogger(__name__)

Bias = Literal["low", "med", "high"]
_VALID_BIASES: tuple[Bias, ...] = ("low", "med", "high")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid int for %s=%r, using default %d", name, raw, default)
        return default


def _parse_bias(raw: str | None) -> Bias:
    value = (raw or "med").strip().lower()
    if value not in _VALID_BIASES:
        logger.warning("Invalid ROUTER_BIAS=%r, falling back to 'med'", raw)
        return "med"
    return value  # type: ignore[return-value]


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for the router."""

    # Decider (local classifier) model
    decider_model: str
    decider_base_url: str | None

    # Lower-tier (cheap) backend
    lower_model: str
    lower_base_url: str | None
    lower_api_key: str | None

    # Higher-tier (quality) backend
    higher_model: str
    higher_base_url: str | None
    higher_api_key: str | None

    # Routing heuristic thresholds
    short_char_threshold: int
    long_char_threshold: int

    # Routing bias
    bias: Bias

    # In-memory log capacity
    log_capacity: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            decider_model=_env("DECIDER_MODEL", "ollama/qwen2.5:3b-instruct") or "ollama/qwen2.5:3b-instruct",
            decider_base_url=_env("DECIDER_BASE_URL"),
            lower_model=_env("LOWER_MODEL", "openai/gpt-oss-120b") or "openai/gpt-oss-120b",
            lower_base_url=_env("LOWER_BASE_URL"),
            lower_api_key=_env("LOWER_API_KEY") or _env("OPENAI_API_KEY"),
            higher_model=_env("HIGHER_MODEL", "anthropic/claude-opus-4-8") or "anthropic/claude-opus-4-8",
            higher_base_url=_env("HIGHER_BASE_URL"),
            higher_api_key=_env("HIGHER_API_KEY") or _env("ANTHROPIC_API_KEY"),
            short_char_threshold=_env_int("ROUTER_SHORT_CHARS", 60),
            long_char_threshold=_env_int("ROUTER_LONG_CHARS", 1500),
            bias=_parse_bias(_env("ROUTER_BIAS")),
            log_capacity=_env_int("ROUTER_LOG_CAPACITY", 1000),
        )


settings = Settings.from_env()
