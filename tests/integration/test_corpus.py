from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "assets" / "samples"
CATEGORIES = {
    "portrait",
    "logo/mark",
    "landscape",
    "line art",
    "busy texture",
    "low contrast",
    "high-contrast graphic",
    "text-heavy",
    "near-monochrome",
    "wide aspect",
}


def test_corpus_is_pre_registered_with_ten_categories() -> None:
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 10
    assert len(manifest["images"]) == 10
    assert {entry["category"] for entry in manifest["images"]} == CATEGORIES
    assert manifest["max_side"] == 640


def test_corpus_files_exist_match_hash_and_size_cap() -> None:
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["images"]:
        path = ROOT / entry["file"]
        assert path.exists(), entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        with Image.open(path) as img:
            assert max(img.size) <= 640
            assert img.size == (entry["width_px"], entry["height_px"])
