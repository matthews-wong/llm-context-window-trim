"""Token count estimator using a character-level heuristic."""

# 1 token ≈ 4 characters for English prose (GPT-tokenizer empirical average).
# This is intentionally approximate — it avoids a heavyweight tokenizer
# dependency while remaining accurate enough for budget decisions.
_CHARS_PER_TOKEN = 4


def estimate(text: str) -> int:
    """Return an estimated token count for *text*."""
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)
