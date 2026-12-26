from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dcomp.ml.data.real_patches import load_patch_pool

_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_pool(path: Path, *, count: int = 3, size: int = 64) -> None:
    rng = np.random.default_rng(0)
    line_map = rng.random((count, 1, size, size)).astype(np.float32)
    strokes = rng.random((count, 10, 4, 2)).astype(np.float32)
    valid = np.zeros((count, 10), dtype=bool)
    valid[:, :4] = True
    np.savez_compressed(
        path,
        line_map=line_map,
        strokes=strokes,
        valid=valid,
        origin_x=np.zeros((count,), dtype=np.int32),
        origin_y=np.zeros((count,), dtype=np.int32),
    )


def test_load_patch_pool_validates_and_caps(tmp_path: Path) -> None:
    path = tmp_path / "patches_train.npz"
    _write_pool(path, count=5)
    pool = load_patch_pool(path)
    assert pool["line_map"].shape == (5, 1, 64, 64)
    assert pool["strokes"].shape == (5, 10, 4, 2)
    assert pool["valid"].shape == (5, 10)
    assert pool["line_map"].dtype == np.float32
    assert pool["strokes"].dtype == np.float32
    assert pool["valid"].dtype == bool

    first = load_patch_pool(path, max_patches=2, seed=4)
    second = load_patch_pool(path, max_patches=2, seed=4)
    assert first["line_map"].shape[0] == 2
    assert second["line_map"].shape[0] == 2
    assert np.array_equal(first["line_map"], second["line_map"])
    assert np.array_equal(first["valid"], second["valid"])
    assert load_patch_pool(path, max_patches=10)["line_map"].shape[0] == 5

    with pytest.raises(ValueError, match="max_patches"):
        load_patch_pool(path, max_patches=-1)
    with pytest.raises(ValueError, match="does not exist"):
        load_patch_pool(tmp_path / "missing.npz")


def test_load_patch_pool_rejects_bad_archives(tmp_path: Path) -> None:
    missing_keys = tmp_path / "missing_keys.npz"
    np.savez_compressed(missing_keys, line_map=np.zeros((1, 1, 64, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="missing arrays"):
        load_patch_pool(missing_keys)

    wrong_shape = tmp_path / "wrong_shape.npz"
    np.savez_compressed(
        wrong_shape,
        line_map=np.zeros((1, 2, 64, 64), dtype=np.float32),
        strokes=np.zeros((1, 10, 4, 2), dtype=np.float32),
        valid=np.zeros((1, 10), dtype=bool),
    )
    with pytest.raises(ValueError, match="line_map"):
        load_patch_pool(wrong_shape)

    non_square = tmp_path / "non_square.npz"
    np.savez_compressed(
        non_square,
        line_map=np.zeros((1, 1, 64, 32), dtype=np.float32),
        strokes=np.zeros((1, 10, 4, 2), dtype=np.float32),
        valid=np.zeros((1, 10), dtype=bool),
    )
    with pytest.raises(ValueError, match="square"):
        load_patch_pool(non_square)

    empty = tmp_path / "empty.npz"
    np.savez_compressed(
        empty,
        line_map=np.zeros((0, 1, 64, 64), dtype=np.float32),
        strokes=np.zeros((0, 10, 4, 2), dtype=np.float32),
        valid=np.zeros((0, 10), dtype=bool),
    )
    with pytest.raises(ValueError, match="empty"):
        load_patch_pool(empty)

    wrong_strokes = tmp_path / "wrong_strokes.npz"
    np.savez_compressed(
        wrong_strokes,
        line_map=np.zeros((1, 1, 64, 64), dtype=np.float32),
        strokes=np.zeros((1, 9, 4, 2), dtype=np.float32),
        valid=np.zeros((1, 10), dtype=bool),
    )
    with pytest.raises(ValueError, match="strokes"):
        load_patch_pool(wrong_strokes)


def test_evaluate_helpers_parse_verify_and_summarize(tmp_path: Path) -> None:
    evaluate = _load_script("evaluate_anime")
    name, path = evaluate.parse_model_spec("fine=checkpoints/real/model.pt")
    assert name == "fine" and path == Path("checkpoints/real/model.pt")
    with pytest.raises(ValueError, match="NAME=PATH"):
        evaluate.parse_model_spec("missing_equals")
    with pytest.raises(ValueError, match="NAME=PATH"):
        evaluate.parse_model_spec("=path.pt")

    image_path = tmp_path / "img.png"
    image_path.write_bytes(b"fake-bytes")
    entry = {
        "path": "img.png",
        "sha256": hashlib.sha256(b"fake-bytes").hexdigest(),
    }
    assert evaluate.verify_manifest_hashes([entry], tmp_path) == 1
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate.verify_manifest_hashes([{**entry, "sha256": "wrong"}], tmp_path)
    with pytest.raises(ValueError, match="missing"):
        evaluate.verify_manifest_hashes([{**entry, "path": "gone.png"}], tmp_path)

    rows = [
        {
            "stroke_count": 4,
            "f1_at_1px": 0.5,
            "f1_at_2px": 0.7,
            "precision_at_2px": 0.8,
            "recall_at_2px": 0.7,
            "chamfer_distance_px": 1.0,
            "runtime_ms": 10.0,
        },
        {
            "stroke_count": 6,
            "f1_at_1px": 0.7,
            "f1_at_2px": 0.9,
            "precision_at_2px": 0.9,
            "recall_at_2px": 0.8,
            "chamfer_distance_px": 3.0,
            "runtime_ms": 20.0,
        },
    ]
    summary = evaluate.summarize_records(rows)
    assert summary["images"] == 2
    assert summary["mean"]["stroke_count"] == pytest.approx(5.0)
    assert summary["median"]["chamfer_distance_px"] == pytest.approx(2.0)
    assert summary["mean"]["f1_at_2px"] == pytest.approx(0.8)
    assert evaluate.summarize_records([]) == {"images": 0, "mean": {}, "median": {}}


def test_evaluate_split_baseline_on_tiny_manifest(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    evaluate = _load_script("evaluate_anime")
    data_dir = tmp_path / "images"
    (data_dir / "Show A").mkdir(parents=True)
    image_path = data_dir / "Show A" / "frame.png"
    image = Image.new("RGB", (96, 96), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([(15, 15), (80, 80)], outline="black", width=3)
    image.save(image_path)
    entry = {
        "path": "Show A/frame.png",
        "show": "Show A",
        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "original_size": [96, 96],
        "processed_size": [96, 96],
        "full_strokes": 4,
    }
    manifest = {
        "data_dir": str(data_dir),
        "images": {"test": [entry], "val": []},
        "shows": {"test": ["Show A"], "val": [], "train": []},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = evaluate.evaluate_split(
        manifest_path=manifest_path,
        data_root=None,
        split="test",
        model_specs=[],
        include_baseline=True,
        max_strokes=200,
        threshold=0.5,
        max_side=128,
        device="cpu",
    )
    assert report["verified_hashes"] == 1
    assert report["evaluated_images"] == 1
    assert "classical" in report["summary"]
    record = report["images"][0]["methods"]["classical"]
    assert record["stroke_count"] >= 1
    assert 0.0 <= record["f1_at_2px"] <= 1.0
    assert record["chamfer_distance_px"] >= 0.0
    assert report["summary"]["classical"]["images"] == 1
    with pytest.raises(ValueError, match="split"):
        evaluate.evaluate_split(
            manifest_path=manifest_path,
            data_root=data_dir,
            split="bogus",
            model_specs=[],
            include_baseline=True,
            max_strokes=200,
            threshold=0.5,
            max_side=128,
            device="cpu",
        )
