import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_queries_reference_existing_documents():
    documents = json.loads(
        (ROOT / "data" / "sample_documents.json").read_text(encoding="utf-8")
    )
    queries = json.loads(
        (ROOT / "data" / "evaluation_queries.json").read_text(encoding="utf-8")
    )
    document_ids = {document["id"] for document in documents}

    assert len(queries) >= 5
    for query in queries:
        assert query["query"].strip()
        assert query["relevance"]
        assert set(query["relevance"]).issubset(document_ids)
        assert all(0 <= grade <= 3 for grade in query["relevance"].values())
