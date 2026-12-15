import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag import Document, HybridRetrievalPipeline, RetrievalConfig


class FakeDense:
    def __init__(self, documents, model_name):
        self.documents = documents

    def search(self, query, top_n):
        if not query.strip():
            raise ValueError("query must not be empty.")
        return [(doc, float(len(self.documents) - i)) for i, doc in enumerate(self.documents[:top_n])]


class FakeBM25:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query, top_n):
        return [(doc, float(i)) for i, doc in enumerate(self.documents[:top_n])]


class FakeReranker:
    def __init__(self, model_name):
        pass

    def rerank(self, query, candidates, top_k):
        return list(reversed(candidates))[:top_k]


@pytest.fixture
def pipeline(monkeypatch):
    import hybrid_rag.pipeline as module

    monkeypatch.setattr(module, "DenseRetriever", FakeDense)
    monkeypatch.setattr(module, "BM25Retriever", FakeBM25)
    monkeypatch.setattr(module, "CrossEncoderReranker", FakeReranker)
    docs = [Document(str(i), f"doc {i}", f"body {i}") for i in range(6)]
    return HybridRetrievalPipeline(docs, RetrievalConfig(final_top_k=2))


def test_search_returns_all_expected_stages(pipeline):
    result = pipeline.search("query")
    assert set(result) == {"vector_only", "hybrid", "hybrid_reranked", "candidate_pool"}
    assert len(result["vector_only"]) == 2
    assert len(result["hybrid_reranked"]) == 2


def test_search_with_depth_zero_final_k_is_rejected(pipeline):
    with pytest.raises(ValueError, match="final_top_k"):
        pipeline.search_with_depth("query", candidate_depth=3, final_top_k=0)


def test_search_with_depth_rejects_invalid_depth(pipeline):
    with pytest.raises(ValueError, match="candidate_depth"):
        pipeline.search_with_depth("query", candidate_depth=0)


def test_search_rejects_blank_query(pipeline):
    with pytest.raises(ValueError, match="query"):
        pipeline.search(" ")
