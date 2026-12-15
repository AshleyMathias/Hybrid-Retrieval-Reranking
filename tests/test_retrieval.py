import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.data import Document
from hybrid_rag.retrieval import BM25Retriever, DenseRetriever, tokenize


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        vectors = {
            "alpha. first document": [1.0, 0.0],
            "beta. second document": [0.0, 1.0],
            "query alpha": [1.0, 0.0],
        }
        return np.asarray([vectors[text] for text in texts], dtype=float)


def test_dense_retriever_orders_by_cosine_similarity():
    docs = [
        Document("a", "alpha", "first document"),
        Document("b", "beta", "second document"),
    ]
    retriever = DenseRetriever(docs, "unused", model=FakeEmbeddingModel())
    hits = retriever.search("query alpha", 2)
    assert [doc.id for doc, _ in hits] == ["a", "b"]


def test_bm25_retriever_finds_exact_keyword():
    docs = [
        Document("a", "BM25", "keyword retrieval"),
        Document("b", "Vectors", "semantic embeddings"),
        Document("c", "RAG", "retrieval augmented generation"),
        Document("d", "Search", "ranking documents with search"),
    ]
    hits = BM25Retriever(docs).search("BM25 keyword", 2)
    assert hits[0][0].id == "a"


@pytest.mark.parametrize("query,top_n", [("", 1), ("   ", 1), ("alpha", 0)])
def test_dense_search_rejects_invalid_input(query, top_n):
    docs = [Document("a", "alpha", "first document")]
    retriever = DenseRetriever(docs, "unused", model=FakeEmbeddingModel())
    with pytest.raises(ValueError):
        retriever.search(query, top_n)


def test_tokenizer_is_case_insensitive():
    assert tokenize("BM25 Keyword") == ["bm25", "keyword"]
