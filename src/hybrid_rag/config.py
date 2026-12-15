"""Configurable settings for the retrieval pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalConfig:
    """Settings can be changed to run different retrieval experiments."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    dense_top_n: int = 100
    bm25_top_n: int = 100
    final_top_k: int = 5
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.dense_top_n < 1 or self.bm25_top_n < 1:
            raise ValueError("Candidate counts must be at least 1.")
        if self.final_top_k < 1:
            raise ValueError("final_top_k must be at least 1.")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
