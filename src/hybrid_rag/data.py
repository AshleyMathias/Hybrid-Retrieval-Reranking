"""Document model and sample-corpus loading."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        return f"{self.title}. {self.text}"


def load_documents(path: str | Path) -> list[Document]:
    """Load documents from a JSON array."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("The document file must contain a JSON array.")

    documents: list[Document] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Document at index {index} must be a JSON object.")

        doc = Document(
            id=str(record.get("id", "")).strip(),
            title=str(record.get("title", "")).strip(),
            text=str(record.get("text", "")).strip(),
        )
        if not doc.id or not doc.text:
            raise ValueError(f"Document at index {index} needs non-empty id and text.")
        if doc.id in seen_ids:
            raise ValueError(f"Duplicate document id: {doc.id}")
        seen_ids.add(doc.id)
        documents.append(doc)

    return documents


def ensure_unique_documents(documents: Iterable[Document]) -> list[Document]:
    """Return documents in order, keeping the first occurrence of each ID."""
    unique: dict[str, Document] = {}
    for document in documents:
        unique.setdefault(document.id, document)
    return list(unique.values())
