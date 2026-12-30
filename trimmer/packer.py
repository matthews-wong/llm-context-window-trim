"""Greedy budget packer: admits ranked chunks that fit within the token budget."""

from dataclasses import dataclass
from typing import Sequence

from .estimator import estimate


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    score: float = 0.0

    @property
    def tokens(self) -> int:
        return estimate(self.text)


@dataclass(frozen=True)
class PackResult:
    admitted: list[Chunk]
    dropped_ids: list[str]
    total_tokens: int


def pack(
    chunks: Sequence[Chunk],
    remaining_budget: int,
) -> PackResult:
    """Greedily admit chunks sorted by score descending until budget is exhausted.

    *remaining_budget* is the token budget available for chunks only (overhead
    for system prompt and query has already been deducted by the caller).
    """
    ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
    admitted: list[Chunk] = []
    dropped: list[str] = []
    used = 0

    for chunk in ranked:
        t = chunk.tokens
        if used + t <= remaining_budget:
            admitted.append(chunk)
            used += t
        else:
            dropped.append(chunk.id)

    return PackResult(admitted=admitted, dropped_ids=dropped, total_tokens=used)
