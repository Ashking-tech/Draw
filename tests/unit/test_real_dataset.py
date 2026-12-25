from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dcomp.ir.strokes import StrokeDocument

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "prepare_anime_dataset", _ROOT / "scripts" / "prepare_anime_dataset.py"
)
assert _SPEC is not None and _SPEC.loader is not None
prepare = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = prepare
_SPEC.loader.exec_module(prepare)


def test_prep_config_validates_parameters() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        prepare.PrepConfig(patch_size=8)
    with pytest.raises(ValueError, match="stride"):
        prepare.PrepConfig(stride=0)
    with pytest.raises(ValueError, match="max_side"):
        prepare.PrepConfig(max_side=32)
    with pytest.raises(ValueError, match="line_threshold"):
        prepare.PrepConfig(line_threshold=2.0)
    with pytest.raises(ValueError, match="tolerance_px"):
        prepare.PrepConfig(tolerance_px=0.0)
    with pytest.raises(ValueError, match="empty_fraction"):
        prepare.PrepConfig(empty_fraction=-0.1)
    with pytest.raises(ValueError, match="empty_reservoir_cap"):
        prepare.PrepConfig(empty_reservoir_cap=0)


def test_choose_split_images_is_show_disjoint_and_deterministic() -> None:
    shows = {
        f"show_{index:02d}": [Path(f"show_{index:02d}/img_{item:02d}.jpg") for item in range(6)]
        for index in range(12)
    }
    kwargs = {
        "train_images": 7,
        "val_images": 4,
        "test_images": 3,
        "val_shows": 2,
        "test_shows": 2,
        "seed": 0,
    }
    first = prepare.choose_split_images(shows, **kwargs)
    second = prepare.choose_split_images(shows, **kwargs)
    assert first == second
    assert len(first.train) == 7
    assert len(first.val) == 4
    assert len(first.test) == 3
    train_shows, val_shows, test_shows = (
        set(first.shows["train"]),
        set(first.shows["val"]),
        set(first.shows["test"]),
    )
    assert not (train_shows & val_shows)
    assert not (train_shows & test_shows)
    assert not (val_shows & test_shows)
    assert len(val_shows) == 2 and len(test_shows) == 2
    for split in ("train", "val", "test"):
        chosen_shows = {show for show, _ in getattr(first, split)}
        assert chosen_shows <= set(first.shows[split])

    other = prepare.choose_split_images(shows, **{**kwargs, "seed": 1})
    assert other.shows["test"] != first.shows["test"]

    with pytest.raises(ValueError, match="train_images"):
        prepare.choose_split_images(shows, **{**kwargs, "train_images": 0})
    with pytest.raises(ValueError, match="val_shows"):
        prepare.choose_split_images(shows, **{**kwargs, "val_shows": 0})
    with pytest.raises(ValueError, match="test_shows"):
        prepare.choose_split_images(shows, **{**kwargs, "test_shows": 0})
    with pytest.raises(ValueError, match="leave at least one"):
        prepare.choose_split_images(shows, **{**kwargs, "val_shows": 10})


def test_extract_patch_strokes_clips_and_ranks() -> None:
    strokes = []
    # One far-away stroke should be ignored.
    strokes.append([[150.0, 150.0], [155.0, 150.0], [160.0, 150.0], [165.0, 150.0]])
    for index in range(11):
        y = 20.0 + index
        strokes.append([[0.0, y], [40.0, y], [80.0, y], [160.0, y]])
    document = StrokeDocument.from_strokes(strokes, image_width=200, image_height=200)
    patch_strokes, valid = prepare.extract_patch_strokes(
        document, 10, 10, patch_size=64, max_strokes=10
    )
    assert patch_strokes.shape == (10, 4, 2)
    assert valid.shape == (10,)
    assert valid.all()
    assert float(patch_strokes.min()) >= 0.0
    assert float(patch_strokes.max()) <= 1.0
    # All ranked strokes should be horizontal at distinct normalized rows.
    normalized_rows = patch_strokes[:, 0, 1]
    assert len(np.unique(normalized_rows)) == 10
    assert float(normalized_rows.min()) <= float(normalized_rows.max())

    empty = StrokeDocument.from_strokes([], image_width=64, image_height=64)
    empty_strokes, empty_valid = prepare.extract_patch_strokes(empty, 0, 0)
    assert empty_strokes.shape == (10, 4, 2)
    assert not empty_valid.any()


def _write_tiny_show(root: Path, show: str, count: int) -> list[Path]:
    show_dir = root / show
    show_dir.mkdir(parents=True)
    paths = []
    for index in range(count):
        image = Image.new("RGB", (112, 92), "white")
        draw = ImageDraw.Draw(image)
        draw.line([(8, 20 + index * 15), (104, 28 + index * 15)], fill="black", width=3)
        draw.ellipse([(30 + index * 5, 28), (66 + index * 5, 66)], outline="black", width=3)
        path = show_dir / f"frame_{index:02d}.png"
        image.save(path)
        paths.append(path)
    return paths


def test_prepare_dataset_writes_manifest_patches_and_test_hashes(tmp_path: Path) -> None:
    data_dir = tmp_path / "anime_images"
    for show_index in range(5):
        _write_tiny_show(data_dir, f"Show {show_index:02d}", 3)
    out_dir = tmp_path / "real_patches" / "pilot"
    cfg = prepare.PrepConfig(
        patch_size=64,
        stride=56,
        max_side=128,
        empty_fraction=0.1,
        seed=3,
    )
    manifest = prepare.prepare_dataset(
        data_dir=data_dir,
        out_dir=out_dir,
        train_images=3,
        val_images=2,
        test_images=1,
        val_shows=1,
        test_shows=1,
        cfg=cfg,
        workers=1,
    )
    assert manifest["shows"]
    assert set(manifest["shows"]["train"]).isdisjoint(manifest["shows"]["val"])
    assert set(manifest["shows"]["train"]).isdisjoint(manifest["shows"]["test"])
    assert set(manifest["shows"]["val"]).isdisjoint(manifest["shows"]["test"])
    assert len(manifest["images"]["train"]) == 3
    assert len(manifest["images"]["val"]) == 2
    assert len(manifest["images"]["test"]) == 1

    for split in ("train", "val", "test"):
        assert (out_dir / f"patches_{split}.npz").is_file()
        with np.load(out_dir / f"patches_{split}.npz") as data:
            assert set(data.files) == {
                "line_map",
                "strokes",
                "valid",
                "origin_x",
                "origin_y",
            }
            count = data["valid"].shape[0]
            assert data["line_map"].shape == (count, 1, 64, 64)
            assert data["strokes"].shape == (count, 10, 4, 2)
            assert data["valid"].shape == (count, 10)
            assert data["line_map"].dtype == np.float32
            assert float(data["line_map"].min()) >= 0.0
            assert float(data["line_map"].max()) <= 1.0
            if count and data["valid"].any():
                assert float(data["strokes"][data["valid"]].min()) >= 0.0
                assert float(data["strokes"][data["valid"]].max()) <= 1.0
    assert manifest["patches"]["train"]["nonempty_patches"] > 0

    saved_manifest = json.loads((out_dir / "manifest.json").read_text())
    assert saved_manifest["selection"]["seed"] == 3
    test_entry = manifest["images"]["test"][0]
    expected_hash = hashlib.sha256((data_dir / test_entry["path"]).read_bytes()).hexdigest()
    assert test_entry["sha256"] == expected_hash
    assert (out_dir / "test_hashes.sha256").read_text().splitlines() == [
        f"{expected_hash}  {test_entry['path']}"
    ]
