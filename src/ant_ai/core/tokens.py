_CHARS_PER_TOKEN = 4


def estimate_tokens(chars: int) -> int:
    """Tokens of `chars` characters, for text the model has not reported the tokens of."""
    return chars // _CHARS_PER_TOKEN
