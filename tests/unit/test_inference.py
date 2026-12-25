from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dcomp.ml.merge import PatchStroke, merge_patch_strokes, sample_cubic_pixels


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
