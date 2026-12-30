#!/usr/bin/env python3
"""Eval script: run the trimmer on sample_request.json and print a results table.

Usage:
    python3 eval.py

All numbers come from the fixture in this repo; no model API key is needed.
Results labelled FIXTURE (offline BM25 scoring against recorded chunks).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from trimmer import RawChunk, TrimRequest, Trimmer

FIXTURE = Path(__file__).parent / "fixtures" / "sample_request.json"

EXPECTED_RELEVANT = {"bm25-overview", "bm25-params", "idf-explanation"}
EXPECTED_IRRELEVANT = {"weather-unrelated"}


def precision_at_k(admitted_ids: list[str], relevant: set[str]) -> float:
    if not admitted_ids:
        return 0.0
    hits = sum(1 for cid in admitted_ids if cid in relevant)
    return hits / len(admitted_ids)


def recall_at_k(admitted_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 1.0
    hits = sum(1 for cid in admitted_ids if cid in relevant)
    return hits / len(relevant)


def main() -> None:
    with open(FIXTURE) as f:
        raw = json.load(f)

    request = TrimRequest(
        system=raw["system"],
        query=raw["query"],
        chunks=[RawChunk(id=c["id"], text=c["text"]) for c in raw["chunks"]],
        budget_tokens=raw["budget_tokens"],
    )

    result = Trimmer().trim(request)
    admitted_ids = [c.id for c in result.admitted_chunks]

    print("=" * 60)
    print("llm-context-window-trim eval  (FIXTURE — offline BM25)")
    print(f"Dataset: {FIXTURE.name}  ({len(raw['chunks'])} chunks)")
    print(f"Query: {request.query!r}")
    print("=" * 60)

    print(f"\nBudget : {result.budget_tokens} tokens")
    print(f"Overhead (system + query): {result.overhead_tokens} tokens")
    print(f"Used   : {result.total_tokens} tokens")
    print(f"Admitted chunks ({len(result.admitted_chunks)}):")
    for c in result.admitted_chunks:
        flag = "✓" if c.id in EXPECTED_RELEVANT else "✗"
        print(f"  {flag} [{c.id}]  score={c.score:.3f}  tokens={c.tokens}")
    print(f"Dropped chunks ({len(result.dropped_chunks)}): {result.dropped_chunks}")

    p = precision_at_k(admitted_ids, EXPECTED_RELEVANT)
    r = recall_at_k(admitted_ids, EXPECTED_RELEVANT)
    irr_admitted = [cid for cid in admitted_ids if cid in EXPECTED_IRRELEVANT]

    print("\n--- Metrics ---")
    print(f"Precision@k : {p:.2f}  ({len(admitted_ids)} admitted)")
    print(f"Recall@k    : {r:.2f}  ({len(EXPECTED_RELEVANT)} relevant chunks)")
    print(f"Irrelevant admitted: {irr_admitted}")
    print("=" * 60)


if __name__ == "__main__":
    main()
