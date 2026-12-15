"""Run the sample retrieval comparison from the repository root."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag import HybridRetrievalPipeline, RetrievalConfig, load_documents  # noqa: E402


def print_results(label, results) -> None:
    print(f"\n{label}")
    print("-" * len(label))
    for rank, (document, score) in enumerate(results, start=1):
        print(f"{rank:>2}. [{score:.4f}] {document.title} ({document.id})")
        print(f"    {document.text[:220]}")


def main() -> None:
    documents = load_documents(ROOT / "data" / "sample_documents.json")
    config = RetrievalConfig(
        dense_top_n=8,
        bm25_top_n=8,
        final_top_k=5,
    )

    print(f"Loaded {len(documents)} sample documents.")
    print("Models may be downloaded the first time you run this script.")

    pipeline = HybridRetrievalPipeline(documents, config)
    query = "How can reranking improve the relevance of RAG search results?"
    comparison = pipeline.search(query)

    print(f"\nQuery: {query}")
    print_results("A. Vector search only", comparison["vector_only"])
    print_results("B. Hybrid retrieval (without reranking)", comparison["hybrid"])
    print_results("C. Hybrid retrieval + reranking", comparison["hybrid_reranked"])
    print(
        f"\nUnique hybrid candidates before reranking: "
        f"{len(comparison['candidate_pool'])}"
    )


if __name__ == "__main__":
    main()
