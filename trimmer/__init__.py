"""llm-context-window-trim — fit a prompt inside a token budget."""

from __future__ import annotations

from dataclasses import dataclass, field

from .bm25 import score_chunks
from .estimator import estimate
from .packer import Chunk, PackResult, pack
from .provider import CompletionRequest, CompletionResponse, FakeProvider, Provider


@dataclass(frozen=True)
class RawChunk:
    id: str
    text: str


@dataclass(frozen=True)
class TrimRequest:
    system: str
    query: str
    chunks: list[RawChunk]
    budget_tokens: int
    # Tokens reserved for the model's output reply (not part of the prompt budget).
    output_reserve: int = 256


@dataclass(frozen=True)
class TrimResult:
    system: str
    query: str
    admitted_chunks: list[Chunk]
    dropped_chunks: list[str]
    total_tokens: int
    budget_tokens: int
    overhead_tokens: int


class Trimmer:
    """Rank chunks by BM25 and pack the highest-scoring ones within the budget."""

    def trim(self, request: TrimRequest) -> TrimResult:
        overhead = estimate(request.system) + estimate(request.query)
        chunk_budget = request.budget_tokens - overhead

        if chunk_budget < 0:
            raise ValueError(
                f"System prompt + query already exceed the budget "
                f"({overhead} > {request.budget_tokens} tokens)"
            )

        texts = [c.text for c in request.chunks]
        scores = score_chunks(request.query, texts) if texts else []

        ranked_chunks = [
            Chunk(id=c.id, text=c.text, score=scores[i])
            for i, c in enumerate(request.chunks)
        ]

        result = pack(ranked_chunks, chunk_budget)

        return TrimResult(
            system=request.system,
            query=request.query,
            admitted_chunks=result.admitted,
            dropped_chunks=result.dropped_ids,
            total_tokens=overhead + result.total_tokens,
            budget_tokens=request.budget_tokens,
            overhead_tokens=overhead,
        )


__all__ = [
    "Trimmer",
    "TrimRequest",
    "TrimResult",
    "RawChunk",
    "Chunk",
    "Provider",
    "FakeProvider",
    "CompletionRequest",
    "CompletionResponse",
]
