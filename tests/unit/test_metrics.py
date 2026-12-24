from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from dcomp.evaluate.metrics import (
    boundary_iou,
    color_delta_e,
    compute_metrics,
    ms_ssim,
    ssim,
)


def test_identical_images_score_perfectly() -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:16, :16] = (200, 30, 30)
    arr[16:, 16:] = (40, 60, 220)
    metrics = compute_metrics(arr, arr)
    assert metrics.ssim == pytest.approx(1.0)
    assert metrics.ms_ssim == pytest.approx(1.0)
    assert metrics.boundary_iou == pytest.approx(1.0)
    assert metrics.delta_e_mean == pytest.approx(0.0, abs=1e-6)
    assert metrics.seam_delta_e == pytest.approx(0.0, abs=1e-6)


def test_shifted_render_scores_lower_and_seam_is_measured() -> None:
    ref = np.zeros((40, 40, 3), dtype=np.uint8)
    ref[8:32, 8:32] = (20, 120, 30)
    out = np.zeros_like(ref)
    out[10:34, 8:32] = (20, 120, 30)
    assert ssim(ref, out) < 0.95
    assert ms_ssim(ref, out) <= 1.0
    assert boundary_iou(ref, out) < 1.0
    mean_de, seam_de = color_delta_e(ref, out)
    assert mean_de > 0.0
    assert seam_de > 0.0


def test_metrics_accept_paths_and_reject_shape_mismatch(tmp_path) -> None:
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.fromarray(np.full((20, 24, 3), 200, dtype=np.uint8)).save(a)
    Image.fromarray(np.full((20, 24, 3), 200, dtype=np.uint8)).save(b)
    assert compute_metrics(a, b).ssim == pytest.approx(1.0)
    tiny = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape mismatch"):
        ssim(np.zeros((20, 20, 3), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.uint8))
    assert boundary_iou(tiny, tiny) == 1.0
