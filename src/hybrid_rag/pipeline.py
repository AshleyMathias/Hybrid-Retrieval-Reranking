"""End-to-end hybrid retrieval and reranking pipeline."""

from .config import RetrievalConfig
from .data import Document
from .fusion import merge_candidates
from .reranking import CrossEncoderReranker
from .retrieval import BM25Retriever, DenseRetriever


class HybridRetrievalPipeline:
    """Build retrieval indexes once, then search them with multiple queries."""

    def __init__(
        self,
        documents: list[Document],
        config: RetrievalConfig | None = None,
    ) -> None:
        if not documents:
            raise ValueError("Provide at least one document.")
        self.config = config or RetrievalConfig()
        self.dense = DenseRetriever(documents, self.config.embedding_model)
        self.bm25 = BM25Retriever(documents)
        self.reranker = CrossEncoderReranker(self.config.reranker_model)

    def vector_only(self, query: str) -> list[tuple[Document, float]]:
        """Return the final Top-K from dense retrieval alone."""
        return self.dense.search(query, self.config.final_top_k)

    def hybrid_without_reranking(
        self, query: str
    ) -> list[tuple[Document, float]]:
        """Return the final Top-K after dense+sparse retrieval and RRF."""
        dense_hits = self.dense.search(query, self.config.dense_top_n)
        bm25_hits = self.bm25.search(query, self.config.bm25_top_n)
        fused = merge_candidates(dense_hits, bm25_hits, self.config.rrf_k)
        return fused[: self.config.final_top_k]

    def search_with_depth(
        self,
        query: str,
        candidate_depth: int,
        final_top_k: int | None = None,
    ) -> dict[str, list[tuple[Document, float]]]:
        """Run hybrid retrieval at a chosen depth and rerank that candidate pool.

        Both dense and BM25 retrieve up to candidate_depth documents. RRF merges
        overlapping IDs, so the unique pool can contain fewer than 2 * depth.
        """
        if not query.strip():
            raise ValueError("query must not be empty.")
        if candidate_depth < 1:
            raise ValueError("candidate_depth must be at least 1.")

        result_count = (
            self.config.final_top_k if final_top_k is None else final_top_k
        )
        if result_count < 1:
            raise ValueError("final_top_k must be at least 1.")

        dense_hits = self.dense.search(query, candidate_depth)
        bm25_hits = self.bm25.search(query, candidate_depth)
        fused = merge_candidates(dense_hits, bm25_hits, self.config.rrf_k)
        reranked = self.reranker.rerank(query, fused, result_count)

        return {
            "hybrid": fused[:result_count],
            "hybrid_reranked": reranked,
            "candidate_pool": fused,
        }

    def search(self, query: str) -> dict[str, list[tuple[Document, float]]]:
        """Return vector-only, hybrid, and hybrid+reranking results."""
        if not query.strip():
            raise ValueError("query must not be empty.")
        dense_hits = self.dense.search(query, self.config.dense_top_n)
        bm25_hits = self.bm25.search(query, self.config.bm25_top_n)
        fused = merge_candidates(dense_hits, bm25_hits, self.config.rrf_k)
        reranked = self.reranker.rerank(
            query, fused, self.config.final_top_k
        )
        return {
            "vector_only": self.dense.search(query, self.config.final_top_k),
            "hybrid": fused[: self.config.final_top_k],
            "hybrid_reranked": reranked,
            "candidate_pool": fused,
        }
