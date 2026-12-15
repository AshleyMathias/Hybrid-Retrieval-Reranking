"""Small, dependency-free ranking metrics for labelled experiments."""

import math
from collections.abc import Sequence


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of known relevant IDs present in the first k results."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not relevant_ids:
        return 0.0
    found = set(ranked_ids[:k]) & relevant_ids
    return len(found) / len(relevant_ids)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Reciprocal rank of the first relevant result; zero if none is found."""
    for rank, document_id in enumerate(ranked_ids, start=1):
        if document_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance: dict[str, int],
    k: int,
) -> float:
    """Normalized discounted cumulative gain using graded relevance labels."""
    if k < 1:
        raise ValueError("k must be at least 1.")

    def gain(score: int) -> float:
        return (2**score - 1) if score > 0 else 0.0

    dcg = sum(
        gain(relevance.get(document_id, 0)) / math.log2(rank + 1)
        for rank, document_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal_scores = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = sum(
        gain(score) / math.log2(rank + 1)
        for rank, score in enumerate(ideal_scores, start=1)
    )
    return dcg / ideal_dcg if ideal_dcg else 0.0
