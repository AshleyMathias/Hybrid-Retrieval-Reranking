"""Compare hybrid retrieval at different candidate depths."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag import HybridRetrievalPipeline, RetrievalConfig, load_documents  # noqa: E402


def show(label, results):
    print(f"\n{label}")
    print("-" * len(label))
    for rank, (document, score) in enumerate(results, start=1):
        print(f"{rank}. {document.title} [{document.id}] score={score:.4f}")


def main():
    documents = load_documents(ROOT / "data" / "sample_documents.json")
    config = RetrievalConfig(final_top_k=5, dense_top_n=10, bm25_top_n=10)
    pipeline = HybridRetrievalPipeline(documents, config)

    query = "How does a cross encoder improve relevance after initial retrieval?"
    print(f"Query: {query}")
    print(f"Corpus size: {len(documents)}")
    print("\nNote: this sample corpus is small. Depths are capped by corpus size.")

    for depth in (3, 5, 10, 20):
        comparison = pipeline.search_with_depth(query, candidate_depth=depth)
        print(
            f"\nCandidate depth per retriever: {depth} | "
            f"Unique fused candidates: {len(comparison['candidate_pool'])}"
        )
        show("Hybrid before reranking", comparison["hybrid"])
        show("Hybrid after reranking", comparison["hybrid_reranked"])


if __name__ == "__main__":
    main()
