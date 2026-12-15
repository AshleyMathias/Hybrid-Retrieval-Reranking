"""Rank fusion helpers."""

from collections import defaultdict

from .data import Document, ensure_unique_documents


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Document, float]]],
    rrf_k: int = 60,
) -> list[tuple[Document, float]]:
    """Fuse ranked lists using RRF; raw scores are intentionally not mixed.

    Each input list must be ordered from most relevant to least relevant.
    The RRF contribution of a document at 1-based rank r is 1 / (rrf_k + r).
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    fused_scores: dict[str, float] = defaultdict(float)
    documents_by_id: dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, (document, _score) in enumerate(ranked_list, start=1):
            documents_by_id[document.id] = document
            fused_scores[document.id] += 1.0 / (rrf_k + rank)

    ordered_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return [(documents_by_id[doc_id], fused_scores[doc_id]) for doc_id in ordered_ids]


def merge_candidates(
    dense: list[tuple[Document, float]],
    sparse: list[tuple[Document, float]],
    rrf_k: int = 60,
) -> list[tuple[Document, float]]:
    """Convenience wrapper for dense + sparse ranked lists."""
    return reciprocal_rank_fusion([dense, sparse], rrf_k=rrf_k)
