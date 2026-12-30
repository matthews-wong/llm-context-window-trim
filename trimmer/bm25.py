"""Lightweight BM25 scorer for ranking chunks against a query."""

import math
import re
from collections import Counter
from typing import Sequence

_K1 = 1.5
_B = 0.75


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def score_chunks(
    query: str,
    corpus: Sequence[str],
) -> list[float]:
    """Return a BM25 score for each document in *corpus* against *query*.

    Uses standard BM25 with k1=1.5, b=0.75.  Scores are non-negative;
    a higher score means greater term overlap with the query.
    """
    if not corpus:
        return []

    tokenized_corpus = [_tokenize(doc) for doc in corpus]
    n = len(tokenized_corpus)
    avg_dl = sum(len(d) for d in tokenized_corpus) / n

    # Build df (document frequency) per term.
    df: dict[str, int] = {}
    for doc_tokens in tokenized_corpus:
        for term in set(doc_tokens):
            df[term] = df.get(term, 0) + 1

    query_terms = _tokenize(query)
    scores: list[float] = []

    for doc_tokens in tokenized_corpus:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        s = 0.0
        for term in query_terms:
            if term not in df:
                continue
            idf = math.log((n - df[term] + 0.5) / (df[term] + 0.5) + 1)
            freq = tf.get(term, 0)
            numerator = freq * (_K1 + 1)
            denominator = freq + _K1 * (1 - _B + _B * dl / avg_dl)
            s += idf * (numerator / denominator)
        scores.append(s)

    return scores
