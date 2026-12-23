"""IR load/save/validate and JSON Schema generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dcomp.ir.model import Document

SCHEMA_PATH = Path("schema/ir-1.0.json")


def document_to_dict(doc: Document) -> dict[str, Any]:
    return doc.model_dump(mode="json")


def dumps_document(doc: Document) -> str:
    """Deterministic, human-readable JSON serialization."""
    return json.dumps(document_to_dict(doc), indent=2, ensure_ascii=False) + "\n"


def save_document(doc: Document, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps_document(doc), encoding="utf-8")
    return target


def load_document(path: str | Path) -> Document:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Document.model_validate(raw)


def generate_schema() -> dict[str, Any]:
    schema = Document.model_json_schema()
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def write_schema(path: str | Path = SCHEMA_PATH) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(generate_schema(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return target
