from __future__ import annotations

import numpy as np
import pytest

from dcomp.evaluate.stroke_metrics import score_rendered_mask
from dcomp.fit.classical import (
    ClassicalBaselineConfig,
    vectorize_classical_image,
    vectorize_classical_line_map,
    vectorize_classical_mask,
)
from dcomp.render.strokes import rasterize_stroke_document


def _score(doc, target: np.ndarray, *, stroke_width: float = 2.0):
    coverage = rasterize_stroke_document(
        doc,
        height=target.shape[0],
        width=target.shape[1],
        stroke_width=stroke_width,
    )
    return score_rendered_mask(
        coverage >= 0.25,
        target,
        stroke_count=len(doc.strokes),
        render_ms=0.0,
    )


def _assert_valid_document(doc, height: int, width: int) -> None:
    assert (doc.image_width, doc.image_height) == (width, height)
    for stroke in doc.strokes:
        for x, y in stroke.points:
            assert 0.0 <= x <= width - 1
            assert 0.0 <= y <= height - 1


def test_classical_config_validates_parameters() -> None:
    with pytest.raises(ValueError, match="line_threshold"):
        ClassicalBaselineConfig(line_threshold=1.5)
    with pytest.raises(ValueError, match="tolerance_px"):
        ClassicalBaselineConfig(tolerance_px=0.0)
    with pytest.raises(ValueError, match="min_component_px"):
        ClassicalBaselineConfig(min_component_px=-1)
    with pytest.raises(ValueError, match="min_stroke_length_px"):
        ClassicalBaselineConfig(min_stroke_length_px=0.0)
    with pytest.raises(ValueError, match="smooth_sigma_px"):
        ClassicalBaselineConfig(smooth_sigma_px=-1.0)
    with pytest.raises(ValueError, match="resample_step_px"):
        ClassicalBaselineConfig(resample_step_px=0.0)
    with pytest.raises(ValueError, match="max_depth"):
        ClassicalBaselineConfig(max_depth=0)
    with pytest.raises(ValueError, match="max_strokes"):
        ClassicalBaselineConfig(max_strokes=0)


def test_vectorize_classical_mask_fits_hollow_rectangle() -> None:
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:100, 30:98] = True
    mask[23:97, 33:95] = False
    doc = vectorize_classical_mask(
        mask, config=ClassicalBaselineConfig(tolerance_px=1.5, max_strokes=200)
    )
    _assert_valid_document(doc, 128, 128)
    assert 4 <= len(doc.strokes) <= 8
    score = _score(doc, mask)
    assert score.f1_at_2px > 0.95
    assert score.chamfer_distance_px < 1.0
    capped = vectorize_classical_mask(
        mask, config=ClassicalBaselineConfig(tolerance_px=1.5, max_strokes=2)
    )
    assert len(capped.strokes) == 2


def test_vectorize_classical_mask_fits_open_line_and_cross() -> None:
    line = np.zeros((96, 96), dtype=bool)
    line[40:44, 10:86] = True
    doc = vectorize_classical_mask(line)
    _assert_valid_document(doc, 96, 96)
    assert len(doc.strokes) == 1
    assert _score(doc, line).f1_at_2px > 0.95

    cross = np.zeros((128, 128), dtype=bool)
    cross[60:64, 10:118] = True
    cross[10:118, 60:64] = True
    cross_doc = vectorize_classical_mask(cross)
    _assert_valid_document(cross_doc, 128, 128)
    assert len(cross_doc.strokes) >= 2
    assert _score(cross_doc, cross).f1_at_2px > 0.85


def test_vectorize_classical_mask_empty_and_small_noise() -> None:
    empty = vectorize_classical_mask(np.zeros((32, 40), dtype=bool))
    assert empty.image_width == 40 and empty.image_height == 32
    assert empty.strokes == []

    noisy = np.zeros((64, 64), dtype=bool)
    noisy[10, 10] = True
    noisy[40:42, 40:42] = True
    filtered = vectorize_classical_mask(noisy, config=ClassicalBaselineConfig(min_component_px=12))
    assert filtered.strokes == []


def test_vectorize_classical_accepts_xdog_line_map_and_image() -> None:
    line_map = np.zeros((64, 64), dtype=np.float32)
    line_map[30:34, 8:56] = 1.0
    doc = vectorize_classical_line_map(line_map)
    assert len(doc.strokes) == 1
    assert _score(doc, line_map > 0.5).f1_at_2px > 0.9

    rgb = np.full((96, 96, 3), 255, dtype=np.uint8)
    rgb[44:48, 12:84] = 0
    image_doc = vectorize_classical_image(rgb)
    _assert_valid_document(image_doc, 96, 96)
    assert len(image_doc.strokes) >= 1
    assert _score(image_doc, rgb[..., 0] < 128).f1_at_2px > 0.7


def test_vectorize_classical_validates_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty 2D"):
        vectorize_classical_mask(np.zeros((4,), dtype=bool))
    with pytest.raises(ValueError, match="non-empty 2D"):
        vectorize_classical_mask(np.zeros((0, 4), dtype=bool))
    with pytest.raises(ValueError, match="non-empty 2D"):
        vectorize_classical_line_map(np.zeros((2, 2, 2), dtype=np.float32))
