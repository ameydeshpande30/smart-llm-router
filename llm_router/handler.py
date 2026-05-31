"""LiteLLM custom-provider handler exposing the router as one model."""

from __future__ import annotations

from typing import Any, AsyncIterator

from litellm import CustomLLM
from litellm.types.utils import GenericStreamingChunk

from llm_router.dashboard import register_routes
from llm_router.orchestrator import agenerate_response, generate_response

# Register dashboard routes against the proxy app at import time.
register_routes()


def _extract_user_input(kwargs: dict[str, Any]) -> str:
    """Pull a short text excerpt of the latest user turn for routing decisions.

    The returned string is ONLY used to pick a backend; the full request
    (system prompt, tools, prior turns, etc.) is forwarded separately.
    """
    messages = kwargs.get("messages") or []
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, list):
            # Anthropic-style content blocks.
            parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif block.get("type") == "tool_result":
                    inner = block.get("content")
                    if isinstance(inner, str):
                        parts.append(inner)
                    elif isinstance(inner, list):
                        parts.extend(
                            b.get("text", "")
                            for b in inner
                            if isinstance(b, dict) and b.get("type") == "text"
                        )
            return " ".join(parts)
        if isinstance(content, str):
            return content
    return ""


class MyCustomLLM(CustomLLM):
    """Single LiteLLM model alias that dispatches to lower/higher backends."""

    def completion(self, *args: Any, **kwargs: Any):
        return generate_response(_extract_user_input(kwargs), **kwargs)

    async def acompletion(self, *args: Any, **kwargs: Any):
        return await agenerate_response(_extract_user_input(kwargs), **kwargs)

    async def astreaming(self, *args: Any, **kwargs: Any) -> AsyncIterator[GenericStreamingChunk]:
        # Force non-streaming on the upstream so we get a complete ModelResponse
        # (with any tool calls intact), then convert to a single chunk.
        kwargs.pop("stream", None)
        response = await agenerate_response(_extract_user_input(kwargs), **kwargs)
        choice = response.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None) or "stop"
        yield GenericStreamingChunk(
            text=content,
            tool_use=None,
            is_finished=True,
            finish_reason=finish_reason,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            index=0,
        )


my_custom_llm = MyCustomLLM()

