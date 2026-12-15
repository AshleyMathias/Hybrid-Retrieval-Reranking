"""Cross-encoder reranking of a retrieved candidate set."""


class CrossEncoderReranker:
    """Score query-document pairs jointly and return the highest scores."""

    def __init__(self, model_name: str, model=None) -> None:
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "Cross-encoder reranking requires sentence-transformers. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc
            model = CrossEncoder(model_name)
        self.model = model

    def rerank(self, query, candidates, top_k):
        if not query.strip():
            raise ValueError("query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not candidates:
            return []

        pairs = [(query, document.content) for document, _ in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        if len(scores) != len(candidates):
            raise ValueError("The reranker must return one score per candidate.")
        ranked = [
            (document, float(score))
            for (document, _), score in zip(candidates, scores)
        ]
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]
