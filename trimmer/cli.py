"""CLI entry point: python3 -m trimmer [--input FILE] [--output FILE]"""

import argparse
import json
import sys

from . import RawChunk, TrimRequest, TrimResult, Trimmer


def _load(path: str | None) -> dict:
    if path:
        with open(path) as f:
            raw = json.load(f)
    else:
        raw = json.load(sys.stdin)

    if not isinstance(raw, dict):
        raise ValueError("Input must be a JSON object")
    return raw


def _parse_request(raw: dict) -> TrimRequest:
    missing = [k for k in ("system", "query", "chunks", "budget_tokens") if k not in raw]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    chunks = []
    for i, item in enumerate(raw["chunks"]):
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError(f"chunks[{i}] must have 'id' and 'text'")
        chunks.append(RawChunk(id=str(item["id"]), text=str(item["text"])))

    return TrimRequest(
        system=str(raw["system"]),
        query=str(raw["query"]),
        chunks=chunks,
        budget_tokens=int(raw["budget_tokens"]),
        output_reserve=int(raw.get("output_reserve", 256)),
    )


def _serialise(result: TrimResult) -> dict:
    return {
        "system": result.system,
        "query": result.query,
        "admitted_chunks": [
            {"id": c.id, "text": c.text, "score": round(c.score, 4), "tokens": c.tokens}
            for c in result.admitted_chunks
        ],
        "dropped_chunks": result.dropped_chunks,
        "total_tokens": result.total_tokens,
        "budget_tokens": result.budget_tokens,
        "overhead_tokens": result.overhead_tokens,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m trimmer",
        description="Trim retrieved chunks to fit within a token budget.",
    )
    parser.add_argument("--input", "-i", metavar="FILE", help="JSON input file (default: stdin)")
    parser.add_argument("--output", "-o", metavar="FILE", help="JSON output file (default: stdout)")
    args = parser.parse_args(argv)

    try:
        raw = _load(args.input)
        request = _parse_request(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        result = Trimmer().trim(request)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out = json.dumps(_serialise(result), indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(out)
    else:
        print(out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
