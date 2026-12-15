"""Cross-encoder reranking of a retrieved candidate set."""

from sentence_transformers import CrossEncoder

from .data import Document


class CrossEncoderReranker:
    """Score query-document pairs jointly and return the highest scores."""

    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_k: int,
    ) -> list[tuple[Document, float]]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not candidates:
            return []

        pairs = [(query, document.content) for document, _ in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = [
            (document, float(score))
            for (document, _), score in zip(candidates, scores)
        ]
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]
