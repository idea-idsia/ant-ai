from functools import cache

import litellm


@cache
def model_context_window(model: str) -> int | None:
    """Return the maximum input tokens recorded for the model."""
    try:
        return litellm.get_model_info(model).get("max_input_tokens")
    except Exception:
        return None
