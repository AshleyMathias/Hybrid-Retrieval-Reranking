import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.data import Document
from hybrid_rag.reranking import CrossEncoderReranker


class FakeCrossEncoder:
    def predict(self, pairs, **kwargs):
        return [0.2, 0.9][: len(pairs)]


def test_reranker_sorts_by_model_score():
    docs = [
        (Document("a", "A", "first"), 0.8),
        (Document("b", "B", "second"), 0.7),
    ]
    reranker = CrossEncoderReranker("unused", model=FakeCrossEncoder())
    assert [doc.id for doc, _ in reranker.rerank("query", docs, 2)] == ["b", "a"]


def test_reranker_handles_empty_candidates():
    reranker = CrossEncoderReranker("unused", model=FakeCrossEncoder())
    assert reranker.rerank("query", [], 3) == []


def test_reranker_rejects_empty_query():
    reranker = CrossEncoderReranker("unused", model=FakeCrossEncoder())
    with pytest.raises(ValueError, match="query"):
        reranker.rerank(" ", [], 1)
