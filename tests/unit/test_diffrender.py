from __future__ import annotations

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dcomp.ml.data.patches import SyntheticPatchConfig, generate_patch  # noqa: E402
from dcomp.render.diffrender import (  # noqa: E402
    coverage_to_rgb,
    render_strokes,
    sample_cubic,
)


def _curve(dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(
        [[[0.2, 0.7], [0.3, 0.2], [0.7, 0.2], [0.8, 0.7]]],
        dtype=dtype,
    )


def test_render_strokes_shapes_bounds_and_invalid_mask() -> None:
    segs = _curve()
    cov = render_strokes(segs, height=32, width=32, stroke_width=2.0, samples_per_segment=10)
    assert cov.shape == (32, 32)
    assert cov.dtype == torch.float32
    assert float(cov.min()) >= 0.0
    assert float(cov.max()) <= 1.0
    assert float(cov.max()) > 0.9
    assert float(cov.mean()) > 0.0

    # Open cubic envelope: corners and bottom-left stay empty.
    assert float(cov[0, 0]) == 0.0
    assert float(cov[31, 31]) == 0.0

    invalid = torch.zeros((1,), dtype=torch.bool)
    empty_valid = render_strokes(segs, height=32, width=32, valid=invalid, samples_per_segment=10)
    assert float(empty_valid.max()) == 0.0

    empty = render_strokes(torch.zeros((0, 4, 2)), height=16, width=16, samples_per_segment=10)
    assert torch.equal(empty, torch.zeros((16, 16)))

    batch = segs.unsqueeze(0).repeat(2, 1, 1, 1)
    batch_out = render_strokes(batch, height=32, width=32, samples_per_segment=10)
    assert batch_out.shape == (2, 32, 32)
    assert torch.allclose(batch_out[0], cov)
    assert torch.allclose(batch_out[1], cov)

    sampled = sample_cubic(segs, samples_per_segment=8)
    assert sampled.shape == (1, 8, 2)
    assert torch.allclose(sampled[0, 0], segs[0, 0])
    assert torch.allclose(sampled[0, -1], segs[0, 3])

    rgb = coverage_to_rgb(cov, background=1.0, ink=0.0)
    assert rgb.shape == (32, 32, 3)
    assert float(rgb.min()) >= 0.0
    assert float(rgb.max()) <= 1.0


def test_render_strokes_has_finite_nonzero_gradients() -> None:
    segs = _curve().clone().requires_grad_(True)
    loss = (
        render_strokes(segs, height=20, width=20, stroke_width=2.0, samples_per_segment=8)
        .pow(2)
        .sum()
    )
    loss.backward()
    assert segs.grad is not None
    assert torch.isfinite(segs.grad).all()
    assert float(segs.grad.abs().sum()) > 0.0

    # Gradients are zero for masked-invalid curves.
    two = _curve().repeat(2, 1, 1).requires_grad_(True)
    valid = torch.tensor([True, False])
    loss = render_strokes(
        two,
        height=20,
        width=20,
        stroke_width=2.0,
        valid=valid,
        samples_per_segment=8,
    ).sum()
    loss.backward()
    assert torch.isfinite(two.grad).all()
    assert float(two.grad[1].abs().sum()) == 0.0
    assert float(two.grad[0].abs().sum()) > 0.0


def test_render_strokes_passes_numerical_gradcheck() -> None:
    segs = _curve(dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda value: render_strokes(
            value,
            height=10,
            width=10,
            stroke_width=2.0,
            samples_per_segment=5,
        ),
        (segs,),
        eps=1e-6,
        atol=1e-3,
        rtol=1e-3,
    )


def test_diffrender_agrees_with_cv2_ink_on_synthetic_patch() -> None:
    cfg = SyntheticPatchConfig(line_width_px=2.0, samples_per_segment=10, max_strokes=10)
    patch = generate_patch(0, split="test", seed=0, config=cfg, family="curves")
    assert patch.stroke_count > 0
    cov = render_strokes(
        torch.from_numpy(patch.strokes),
        height=cfg.patch_size,
        width=cfg.patch_size,
        valid=torch.from_numpy(patch.valid),
        stroke_width=2.0,
        samples_per_segment=cfg.samples_per_segment,
    ).numpy()
    ink = patch.line_map
    corr = float(np.corrcoef(cov.ravel(), ink.ravel())[0, 1])
    assert corr > 0.65

    a = cov > 0.25
    b = ink > 0.25
    kernel = np.ones((3, 3), np.uint8)
    a_d = cv2.dilate(a.astype(np.uint8), kernel) > 0
    b_d = cv2.dilate(b.astype(np.uint8), kernel) > 0
    iou = float((a_d & b_d).sum()) / max(1, int((a_d | b_d).sum()))
    assert iou > 0.5
