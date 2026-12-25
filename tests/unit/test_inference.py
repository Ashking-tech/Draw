from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dcomp.ml.merge import (
    PatchStroke,
    fit_cubic_to_polyline,
    merge_patch_strokes,
    sample_cubic_pixels,
)


def _line_points(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array(
        [
            [x0, y0],
            [x0 + (x1 - x0) / 3, y0 + (y1 - y0) / 3],
            [x0 + 2 * (x1 - x0) / 3, y0 + 2 * (y1 - y0) / 3],
            [x1, y1],
        ],
        dtype=np.float64,
    )


def test_sample_cubic_pixels_endpoints() -> None:
    points = _line_points(2.0, 3.0, 30.0, 40.0)
    sampled = sample_cubic_pixels(points, samples=9)
    assert sampled.shape == (9, 2)
    assert np.allclose(sampled[0], points[0])
    assert np.allclose(sampled[-1], points[-1])


def test_merge_patch_strokes_dedupes_and_caps() -> None:
    base = _line_points(10.0, 10.0, 40.0, 40.0)
    shifted = base + np.array([0.7, -0.4])
    other = _line_points(10.0, 45.0, 40.0, 5.0)
    candidates = [
        PatchStroke(points=shifted, existence=0.8, origin=(0, 0)),
        PatchStroke(points=base, existence=0.9, origin=(8, 0)),
        PatchStroke(points=other, existence=0.7, origin=(0, 0)),
        PatchStroke(points=_line_points(5.0, 5.0, 5.1, 5.1), existence=0.99, origin=(0, 0)),
    ]
    kept = merge_patch_strokes(candidates, dedupe_tolerance_px=2.5)
    assert len(kept) == 2
    assert kept[0].existence == pytest.approx(0.9)
    assert all(stroke.existence != pytest.approx(0.99) for stroke in kept)
    capped = merge_patch_strokes(candidates, dedupe_tolerance_px=2.5, max_strokes=1)
    assert len(capped) == 1 and capped[0].existence == pytest.approx(0.9)
    with pytest.raises(ValueError, match="dedupe_tolerance_px"):
        merge_patch_strokes(candidates, dedupe_tolerance_px=-1.0)
    with pytest.raises(ValueError, match="max_strokes"):
        merge_patch_strokes(candidates, max_strokes=-1)


def test_fit_cubic_to_polyline_recovers_straight_line() -> None:
    points = np.array([[5.0, 30.0], [20.0, 40.0], [35.0, 50.0], [55.0, 63.0]])
    polyline = sample_cubic_pixels(points, samples=30)
    controls, max_error = fit_cubic_to_polyline(polyline)
    assert max_error < 0.01
    assert np.allclose(controls[0], points[0])
    assert np.allclose(controls[-1], points[-1])
    assert controls.shape == (4, 2)
    curved = np.array([[0.0, 0.0], [10.0, -8.0], [20.0, 8.0], [30.0, 0.0]])
    _, curved_error = fit_cubic_to_polyline(sample_cubic_pixels(curved, samples=24))
    assert 0.0 < curved_error < 4.0


def test_merge_patch_strokes_joins_aligned_fragments() -> None:
    left = _line_points(10.0, 20.0, 24.0, 20.0)
    right = _line_points(28.0, 20.0, 42.0, 20.0)
    reversed_right = right[::-1]
    candidates = [
        PatchStroke(points=left, existence=0.8, origin=(0, 0)),
        PatchStroke(points=reversed_right, existence=0.9, origin=(8, 0)),
    ]
    kept = merge_patch_strokes(candidates, max_strokes=10)
    assert len(kept) == 1
    joined = kept[0]
    endpoints = sorted([joined.points[0], joined.points[-1]], key=lambda p: p[0])
    assert np.allclose(endpoints[0], [10.0, 20.0], atol=1e-6)
    assert np.allclose(endpoints[1], [42.0, 20.0], atol=1e-6)
    assert np.allclose(joined.points[:, 1], 20.0, atol=1e-5)
    assert joined.existence == pytest.approx(0.85, abs=1e-6)
    assert joined.origin == (8, 0)

    misaligned = [
        PatchStroke(points=left, existence=0.9, origin=(0, 0)),
        PatchStroke(points=_line_points(24.0, 20.0, 24.0, 34.0), existence=0.9, origin=(0, 0)),
    ]
    assert len(merge_patch_strokes(misaligned)) == 2
    far_apart = [
        PatchStroke(points=left, existence=0.9, origin=(0, 0)),
        PatchStroke(points=_line_points(45.0, 20.0, 59.0, 20.0), existence=0.9, origin=(0, 0)),
    ]
    assert len(merge_patch_strokes(far_apart, join_gap_px=14.0)) == 2
    assert len(merge_patch_strokes(far_apart, join_gap_px=24.0)) == 1
    assert len(merge_patch_strokes(candidates, join_gap_px=0)) == 2
    with pytest.raises(ValueError, match="join_gap_px"):
        merge_patch_strokes(candidates, join_gap_px=-1.0)
    with pytest.raises(ValueError, match="join_max_angle_deg"):
        merge_patch_strokes(candidates, join_max_angle_deg=0.0)
    with pytest.raises(ValueError, match="join_max_fit_error_px"):
        merge_patch_strokes(candidates, join_max_fit_error_px=-1.0)


def test_merge_patch_strokes_cap_prefers_longer_strokes() -> None:
    long_low_confidence = _line_points(10.0, 10.0, 40.0, 30.0)
    short_high_confidence = _line_points(100.0, 100.0, 103.0, 104.0)
    candidates = [
        PatchStroke(points=short_high_confidence, existence=0.99, origin=(0, 0)),
        PatchStroke(points=long_low_confidence, existence=0.5, origin=(0, 0)),
    ]
    kept = merge_patch_strokes(candidates, max_strokes=1)
    assert len(kept) == 1
    assert kept[0].existence == pytest.approx(0.5)
    assert np.allclose(kept[0].points[0], [10.0, 10.0])
    assert np.allclose(kept[0].points[-1], [40.0, 30.0])


def test_load_stroke_model_round_trip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from dcomp.ml.inference import load_stroke_model
    from dcomp.ml.models import StrokeModelConfig, StrokePredictor

    cfg = StrokeModelConfig(d_model=16, n_heads=2, n_layers=1, dim_feedforward=32)
    model = StrokePredictor(cfg)
    path = tmp_path / "tiny.pt"
    torch.save(
        {"model_state": model.state_dict(), "model_config": cfg.__dict__},
        path,
    )
    loaded, payload = load_stroke_model(path, device="cpu")
    assert loaded.training is False
    assert payload["model_config"]["d_model"] == 16
    sample = torch.zeros(2, 1, 64, 64)
    with torch.no_grad():
        out = loaded(sample)
    assert tuple(out["points"].shape) == (2, 10, 4, 2)
    assert tuple(out["exist_logits"].shape) == (2, 10)
    bad = tmp_path / "bad.pt"
    torch.save({"not_a_model": 1}, bad)
    with pytest.raises(ValueError, match="not a dcomp stroke model checkpoint"):
        load_stroke_model(bad, device="cpu")


def test_vectorize_line_map_tiles_and_exports_strokes() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from dcomp.ml.inference import vectorize_line_map

    class StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, line_map: torch.Tensor) -> dict[str, torch.Tensor]:
            batch = line_map.shape[0]
            points = torch.zeros((batch, 10, 4, 2), dtype=torch.float32)
            points[:, 0, 0] = torch.tensor([0.2, 0.2])
            points[:, 0, 1] = torch.tensor([0.4, 0.4])
            points[:, 0, 2] = torch.tensor([0.6, 0.6])
            points[:, 0, 3] = torch.tensor([0.8, 0.8])
            logits = torch.full((batch, 10), -20.0)
            logits[:, 0] = 5.0
            return {"points": points, "exist_logits": logits}

    model = StubModel().eval()
    line_map = np.zeros((64, 64), dtype=np.float32)
    line_map[12:20, 12:20] = 1.0
    result = vectorize_line_map(model, line_map, threshold=0.5, device="cpu")
    assert result.patch_count == 1
    assert result.candidate_strokes == 1
    assert result.kept_strokes == 1
    doc = result.document
    assert (doc.image_width, doc.image_height) == (64, 64)
    stroke = doc.strokes[0]
    assert np.allclose(stroke.points, [[12.6, 12.6], [25.2, 25.2], [37.8, 37.8], [50.4, 50.4]])

    result_empty = vectorize_line_map(model, line_map, threshold=0.999999, device="cpu")
    assert result_empty.kept_strokes == 0
    with pytest.raises(ValueError, match="2D"):
        vectorize_line_map(model, np.zeros((2, 2, 2)), device="cpu")
    with pytest.raises(ValueError, match="threshold"):
        vectorize_line_map(model, line_map, threshold=1.5, device="cpu")
