"""Pure-Python retrieval metrics (no model needed, easy to unit-test).

Retrieval returns chunks, but we score at the *document* level: the ranked
list of chunks is collapsed to a ranked list of unique documents (first
appearance wins), then compared to the one expected source document.
"""
from __future__ import annotations


def unique_docs(ranked_doc_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for d in ranked_doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def rank_of(expected: str, ranked_doc_ids: list[str]) -> int | None:
    """1-based rank of the expected document, or None if it was not retrieved."""
    docs = unique_docs(ranked_doc_ids)
    return docs.index(expected) + 1 if expected in docs else None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    """Fraction of questions whose expected document is within the top k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    """Mean reciprocal rank; a miss counts as 0."""
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    """Fraction of expected keywords that appear (case-insensitive) in the answer."""
    if not keywords:
        return 0.0
    a = answer.lower()
    return sum(1 for k in keywords if k.lower() in a) / len(keywords)
