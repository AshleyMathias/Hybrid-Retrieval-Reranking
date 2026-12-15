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
        return self.dense.search(query, self.config.final_top_k)

    def hybrid_without_reranking(
        self, query: str
    ) -> list[tuple[Document, float]]:
        dense_hits = self.dense.search(query, self.config.dense_top_n)
        bm25_hits = self.bm25.search(query, self.config.bm25_top_n)
        fused = merge_candidates(dense_hits, bm25_hits, self.config.rrf_k)
        return fused[: self.config.final_top_k]

    def search(self, query: str) -> dict[str, list[tuple[Document, float]]]:
        """Return all three approaches for easy side-by-side comparison."""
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
