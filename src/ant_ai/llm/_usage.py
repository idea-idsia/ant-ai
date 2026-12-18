from __future__ import annotations

from typing import Any

from ant_ai.core.response import TokenUsage


def token_usage(usage: Any) -> TokenUsage | None:
    """The usage of an OpenAI-shaped response, in the library's own type."""
    if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
        return None
    prompt = getattr(usage, "prompt_tokens_details", None)
    completion = getattr(usage, "completion_tokens_details", None)
    return TokenUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cache_read_tokens=getattr(prompt, "cached_tokens", None) or 0,
        reasoning_tokens=getattr(completion, "reasoning_tokens", None) or 0,
    )
