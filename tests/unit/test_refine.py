import numpy as np
import torch

from dcomp.ml.refine import RefinementConfig, refine_strokes
from dcomp.render.diffrender import render_stroke_windows, render_strokes


def test_render_stroke_windows_matches_full_render_for_square_image() -> None:
    segments = torch.tensor(
        [[[0.1, 0.2], [0.3, 0.7], [0.7, 0.1], [0.9, 0.8]]], dtype=torch.float32
    )
    full = render_strokes(
        segments, height=16, width=16, stroke_width=1.6, samples_per_segment=12
    )
    window = render_stroke_windows(
        segments,
        height=16,
        width=16,
        origins=torch.zeros((1, 2), dtype=torch.long),
        window_size=16,
        stroke_width=1.6,
        samples_per_segment=12,
    )[0]
    assert torch.allclose(full, window, atol=1e-5)


def test_refine_strokes_snaps_offset_line_toward_target() -> None:
    height, width = 48, 64
    yy = np.arange(height, dtype=np.float32)[:, None]
    line_map = np.exp(-0.5 * ((yy - 24.0) / 1.2) ** 2) * np.ones((1, width), np.float32)
    init = np.array(
        [[8.0, 20.0], [24.0, 20.0], [40.0, 20.0], [56.0, 20.0]], dtype=np.float64
    )
    cfg = RefinementConfig(steps=30, lr_px=0.5, window_size=48, band_px=8.0)
    refined = refine_strokes(init[None], line_map, config=cfg, device="cpu")
    assert refined.shape == (1, 4, 2)
    init_err = float(np.abs(init[:, 1] - 24.0).mean())
    refined_err = float(np.abs(refined[0, :, 1] - 24.0).mean())
    assert refined_err < init_err - 1.0
    assert np.all((refined[..., 0] >= 0) & (refined[..., 0] <= width - 1))
    assert np.all((refined[..., 1] >= 0) & (refined[..., 1] <= height - 1))
