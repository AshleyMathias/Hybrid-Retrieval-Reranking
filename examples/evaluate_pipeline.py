"""Evaluate retrieval stages against a small hand-labelled query set."""

from pathlib import Path
import json
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag import HybridRetrievalPipeline, RetrievalConfig, load_documents  # noqa: E402
from hybrid_rag.evaluation import ndcg_at_k, reciprocal_rank, recall_at_k  # noqa: E402


def main() -> None:
    documents = load_documents(ROOT / "data" / "sample_documents.json")
    queries = json.loads(
        (ROOT / "data" / "evaluation_queries.json").read_text(encoding="utf-8")
    )
    k = 5
    pipeline = HybridRetrievalPipeline(
        documents,
        RetrievalConfig(dense_top_n=10, bm25_top_n=10, final_top_k=k),
    )
    totals = defaultdict(lambda: {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0})
    methods = ("BM25", "Vector", "Hybrid RRF", "Hybrid + reranking")

    for item in queries:
        query = item["query"]
        relevance = item["relevance"]
        relevant_ids = {doc_id for doc_id, grade in relevance.items() if grade > 0}
        stages = pipeline.search(query)
        rankings = {
            "BM25": pipeline.bm25.search(query, k),
            "Vector": stages["vector_only"],
            "Hybrid RRF": stages["hybrid"],
            "Hybrid + reranking": stages["hybrid_reranked"],
        }
        print(f"\n{item['id']}: {query}")
        for method in methods:
            ranked_ids = [doc.id for doc, _ in rankings[method]]
            recall = recall_at_k(ranked_ids, relevant_ids, k)
            mrr = reciprocal_rank(ranked_ids, relevant_ids)
            ndcg = ndcg_at_k(ranked_ids, relevance, k)
            totals[method]["recall"] += recall
            totals[method]["mrr"] += mrr
            totals[method]["ndcg"] += ndcg
            print(
                f"  {method:<22} Recall@{k}={recall:.3f} "
                f"MRR={mrr:.3f} nDCG@{k}={ndcg:.3f}"
            )

    print(f"\nMean metrics across {len(queries)} labelled queries (k={k})")
    print(f"{'Method':<22} {'Recall@5':>9} {'MRR':>8} {'nDCG@5':>9}")
    print("-" * 52)
    for method in methods:
        means = {
            metric: value / len(queries)
            for metric, value in totals[method].items()
        }
        print(
            f"{method:<22} {means['recall']:>9.3f} "
            f"{means['mrr']:>8.3f} {means['ndcg']:>9.3f}"
        )
    print(
        "\nThese scores describe only this small, manually labelled teaching set. "
        "They are not a general benchmark or a guarantee that one method always wins."
    )


if __name__ == "__main__":
    main()
