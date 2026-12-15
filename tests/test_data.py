import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.data import load_documents


def test_load_documents_reads_valid_json(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(
        json.dumps([{"id": "1", "title": "Title", "text": "Body"}]),
        encoding="utf-8",
    )
    docs = load_documents(path)
    assert len(docs) == 1
    assert docs[0].content == "Title. Body"


def test_load_documents_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(
        json.dumps([
            {"id": "1", "title": "A", "text": "first"},
            {"id": "1", "title": "B", "text": "second"},
        ]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_documents(path)


def test_load_documents_requires_array(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps({"id": "1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_documents(path)
