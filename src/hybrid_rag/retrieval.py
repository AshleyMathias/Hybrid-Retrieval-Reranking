"""Dense vector and sparse BM25 candidate retrieval."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .data import Document


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Simple, transparent tokenizer for the BM25 teaching example."""
    return _TOKEN_PATTERN.findall(text.lower())


class DenseRetriever:
    """Cosine-similarity retrieval using sentence-transformer embeddings."""

    def __init__(self, documents: list[Document], model_name: str, model=None) -> None:
        if not documents:
            raise ValueError("Cannot index an empty document collection.")
        self.documents = documents
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Dense retrieval requires sentence-transformers. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc
            model = SentenceTransformer(model_name)
        self.model = model
        texts = [doc.content for doc in documents]
        self.embeddings = np.asarray(
            self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
        )

    def search(self, query: str, top_n: int) -> list[tuple[Document, float]]:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        scores = self.embeddings @ query_vector
        indices = np.argsort(-scores, kind="stable")[:top_n]
        return [(self.documents[int(i)], float(scores[int(i)])) for i in indices]


class BM25Retriever:
    """Keyword retrieval using BM25Okapi."""

    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("Cannot index an empty document collection.")
        self.documents = documents
        self.model = BM25Okapi([tokenize(doc.content) for doc in documents])

    def search(self, query: str, top_n: int) -> list[tuple[Document, float]]:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")
        scores = self.model.get_scores(tokenize(query))
        indices = np.argsort(-scores, kind="stable")[:top_n]
        return [(self.documents[int(i)], float(scores[int(i)])) for i in indices]
