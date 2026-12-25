from __future__ import annotations

import numpy as np
import pytest

from dcomp.ml.data.patches import (
    FAMILIES,
    MAX_STROKES,
    PATCH_SIZE,
    SyntheticPatchConfig,
    collate_patches,
    derive_patch_seed,
    generate_patch,
    generate_patch_pool,
    patches_to_torch,
    tile_origins,
)
from dcomp.ml.data.raster import render_cubics_cv2


def test_derive_patch_seed_is_stable_and_split_separated() -> None:
    assert derive_patch_seed(7, "train", 3) == derive_patch_seed(7, "train", 3)
    assert derive_patch_seed(7, "train", 3) != derive_patch_seed(7, "train", 4)
    assert len({derive_patch_seed(7, s, 1) for s in ("train", "val", "test")}) == 3
    with pytest.raises(ValueError, match="unknown split"):
        derive_patch_seed(7, "bogus", 1)
    with pytest.raises(ValueError, match="index"):
        derive_patch_seed(7, "train", -1)


def test_generate_patch_deterministic_and_contract() -> None:
    cfg = SyntheticPatchConfig()
    a = generate_patch(9, split="train", seed=5, config=cfg)
    b = generate_patch(9, split="train", seed=5, config=cfg)
    other = generate_patch(10, split="train", seed=5, config=cfg)
    assert a.seed == b.seed == derive_patch_seed(5, "train", 9)
    assert a.family == b.family and a.stroke_count == b.stroke_count
    assert np.array_equal(a.line_map, b.line_map)
    assert np.array_equal(a.strokes, b.strokes)
    assert np.array_equal(a.valid, b.valid)
    assert not np.array_equal(a.line_map, other.line_map)

    for family in (*FAMILIES, "empty"):
        patch = generate_patch(4, split="val", seed=1, config=cfg, family=family)
        assert patch.line_map.shape == (PATCH_SIZE, PATCH_SIZE)
        assert patch.line_map.dtype == np.float32
        assert float(patch.line_map.min()) >= 0.0 and float(patch.line_map.max()) <= 1.0
        assert patch.strokes.shape == (MAX_STROKES, 4, 2)
        assert patch.valid.shape == (MAX_STROKES,)
        assert patch.valid.sum() == patch.stroke_count <= cfg.max_strokes
        if family == "empty":
            assert patch.stroke_count == 0
            assert float(patch.line_map.max()) == 0.0
            assert not patch.strokes.any()
        else:
            assert 1 <= patch.stroke_count <= cfg.max_strokes
            assert float(patch.line_map.max()) > 0.5
            assert np.all(patch.valid[: patch.stroke_count])
            assert not patch.valid[patch.stroke_count :].any()
            coords = patch.strokes[patch.valid]
            assert float(coords.min()) >= 0.0 and float(coords.max()) <= 1.0
            assert not patch.strokes[~patch.valid].any()
    with pytest.raises(ValueError, match="unknown family"):
        generate_patch(0, family="bogus", config=cfg)


def test_milestone_stroke_caps_and_config_validation() -> None:
    for cap in (1, 3, 10):
        cfg = SyntheticPatchConfig(max_strokes=cap)
        pool = generate_patch_pool(40, split="test", seed=3, config=cfg)
        counts = pool["valid"].sum(axis=1)
        assert int(counts.max()) <= cap
        assert counts.max() >= 1
    # Across a larger draw, stroke counts actually reach the cap and vary.
    pool = generate_patch_pool(200, split="train", seed=0, config=SyntheticPatchConfig())
    counts = pool["valid"].sum(axis=1)
    assert int(counts.max()) == MAX_STROKES
    assert len(set(int(c) for c in counts)) >= 4
    assert any(pool["family"] == "empty")
    with pytest.raises(ValueError, match="max_strokes"):
        SyntheticPatchConfig(max_strokes=0)
    with pytest.raises(ValueError, match="max_strokes"):
        SyntheticPatchConfig(max_strokes=MAX_STROKES + 1)
    with pytest.raises(ValueError, match="overlap"):
        SyntheticPatchConfig(overlap=64)
    with pytest.raises(ValueError, match="empty_probability"):
        SyntheticPatchConfig(empty_probability=1.0)


def test_collate_pool_and_torch_conversion() -> None:
    pool = generate_patch_pool(5, split="train", seed=2)
    assert pool["line_map"].shape == (5, 1, 64, 64)
    assert pool["strokes"].shape == (5, 10, 4, 2)
    assert pool["valid"].shape == (5, 10)
    assert pool["family"].shape == (5,)
    single = [generate_patch(i, split="train", seed=2) for i in range(5)]
    batch = collate_patches(single)
    for key in ("line_map", "strokes", "valid", "family"):
        assert np.array_equal(pool[key], batch[key])
    with pytest.raises(ValueError, match="empty"):
        collate_patches([])
    pytest.importorskip("torch")
    tensors = patches_to_torch(pool)
    assert tuple(tensors["line_map"].shape) == (5, 1, 64, 64)
    assert tuple(tensors["strokes"].shape) == (5, 10, 4, 2)


def test_rasterizer_and_tile_origins() -> None:
    cfg = SyntheticPatchConfig()
    patch = generate_patch(0, split="train", seed=0, config=cfg, family="curves")
    blank = render_cubics_cv2(patch.strokes, height=64, width=64, valid=np.zeros(10, dtype=bool))
    assert blank.shape == (64, 64) and float(blank.max()) == 0.0
    assert tile_origins(10) == [0]
    assert tile_origins(64) == [0]
    assert tile_origins(65) == [0, 1]
    assert tile_origins(120) == [0, 56]
    assert tile_origins(121) == [0, 56, 57]
    assert tile_origins(200) == [0, 56, 112, 136]
    with pytest.raises(ValueError, match="length"):
        tile_origins(0)
