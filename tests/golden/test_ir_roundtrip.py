from __future__ import annotations

import json
from pathlib import Path

from dcomp.ir import dumps_document, generate_schema, load_document, save_document

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "triangle_ir.json"
SCHEMA = ROOT / "schema" / "ir-1.0.json"


def test_golden_ir_roundtrips_byte_identically(tmp_path: Path) -> None:
    doc = load_document(GOLDEN)
    assert dumps_document(doc) == GOLDEN.read_text(encoding="utf-8")

    out = save_document(doc, tmp_path / "roundtrip.json")
    assert out.read_bytes() == GOLDEN.read_bytes()
    assert load_document(out) == doc


def test_committed_schema_is_up_to_date() -> None:
    expected = json.dumps(generate_schema(), indent=2) + "\n"
    assert SCHEMA.read_text(encoding="utf-8") == expected
