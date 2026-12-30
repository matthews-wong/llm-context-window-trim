# llm-context-window-trim

Fit a prompt inside a token budget by ranking retrieved chunks with BM25 and
greedily packing the highest-scoring ones that still leave room for the system
prompt, query, and output reserve.

## Why

LLM calls fail or degrade when the assembled prompt overshoots the context
window. The naive fix — truncating at the token limit — slices mid-sentence and
discards useful content. This tool trims intelligently: it scores every retrieved
chunk against the query, then fills the remaining budget from most-relevant to
least-relevant, stopping before overflow.

## Design

```
query + system_prompt + retrieved_chunks  →  trimmer  →  packed_prompt
```

- **Token estimator** — character-level heuristic (`len(text) // 4`) used as a
  fast offline proxy; accurate enough for budget decisions.
- **BM25 ranker** — pure-Python IDF scorer (no downloads). Chunks with higher
  term overlap with the query get priority.
- **Greedy packer** — iterates ranked chunks, admits each one if it fits in the
  remaining budget; stops early once the budget is exhausted.
- **Provider seam** — a `Provider` interface (`complete(request) -> response`)
  with a `FakeProvider` for fully offline testing.

## Install

No build step. Requires Python 3.12+, stdlib only.

```bash
# run the CLI directly
python3 -m trimmer --help
```

## Usage

```bash
# trim from JSON on stdin
echo '{
  "system": "You are a helpful assistant.",
  "query": "What is BM25?",
  "chunks": [
    {"id": "c1", "text": "BM25 is a bag-of-words retrieval function..."},
    {"id": "c2", "text": "Neural networks are used in deep learning..."},
    {"id": "c3", "text": "BM25 ranks documents by term frequency and IDF..."}
  ],
  "budget_tokens": 100
}' | python3 -m trimmer

# or point to a JSON file
python3 -m trimmer --input request.json --output result.json
```

### Output schema

```json
{
  "system": "...",
  "query": "...",
  "admitted_chunks": [
    {"id": "c1", "text": "...", "score": 1.23, "tokens": 42}
  ],
  "dropped_chunks": ["c2"],
  "total_tokens": 98,
  "budget_tokens": 100,
  "overhead_tokens": 15
}
```

`admitted_chunks` are sorted by relevance score descending. `dropped_chunks`
lists the ids of chunks that did not fit.

## Validate

```bash
python3 -m unittest discover -s tests -v
# or
make validate
```

All tests run offline against fixture data; no model API key required.

## Eval

```bash
python3 eval.py
```

Runs the trimmer on `fixtures/sample_request.json` (5 chunks, 150-token budget,
BM25 query: *"How does BM25 rank documents and what are its key parameters?"*) and
prints a results table. Numbers below come from that script on this fixture:

| Metric | Value |
|---|---|
| Budget | 150 tokens |
| Admitted chunks | 2 / 5 |
| Precision@k | 1.00 |
| Recall@k | 0.67 |
| Irrelevant admitted | 0 |

Recall is 0.67 because the third relevant chunk (`idf-explanation`) is out-ranked
by a less-relevant chunk (`neural-rankers`) under BM25 and both cannot fit in the
remaining budget — an expected greedy-packer trade-off. All numbers labelled
FIXTURE (offline BM25 on recorded chunks, no model API).

## Project structure

```
trimmer/
  __init__.py     — public API (Trimmer, TrimRequest, TrimResult)
  bm25.py         — IDF-based BM25 scorer
  estimator.py    — token count estimator
  packer.py       — greedy budget packer
  provider.py     — Provider interface + FakeProvider
  cli.py          — __main__ entry point
tests/
  test_bm25.py
  test_estimator.py
  test_packer.py
  test_trimmer.py
  test_cli.py
```
