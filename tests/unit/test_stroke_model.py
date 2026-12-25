from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dcomp.ml.data.patches import (  # noqa: E402
    SyntheticPatchConfig,
    collate_patches,  # noqa: E402
    generate_patch,
    patches_to_torch,
)
from dcomp.ml.losses import StrokeLossWeights, stroke_matching_loss  # noqa: E402
from dcomp.ml.models import StrokeModelConfig, StrokePredictor  # noqa: E402


def test_default_model_shape_param_count_and_parameter_budget() -> None:
    cfg = StrokeModelConfig()
    model = StrokePredictor(cfg)
    count = model.parameter_count()
    assert 2_000_000 <= count <= 5_000_000, count
    model.eval()
    x = torch.rand(3, 1, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["points"].shape == (3, 10, 4, 2)
    assert out["exist_logits"].shape == (3, 10)
    assert torch.isfinite(out["points"]).all()
    assert torch.isfinite(out["exist_logits"]).all()
    assert float(out["points"].min()) >= 0.0
    assert float(out["points"].max()) <= 1.0
    with pytest.raises(ValueError, match="channels"):
        model(torch.rand(1, 2, 64, 64))
    with pytest.raises(ValueError, match="64x64"):
        model(torch.rand(1, 1, 32, 32))
    assert cfg.max_strokes == 10
    assert cfg.patch_size == 64


def test_matching_loss_perfect_and_reversed_orientation() -> None:
    points = torch.rand(1, 10, 4, 2, requires_grad=True)
    target = torch.zeros_like(points)
    with torch.no_grad():
        target[0, :3] = points[0, :3]
    valid = torch.zeros(1, 10, dtype=torch.bool)
    valid[0, :3] = True
    logits = torch.full((1, 10), -10.0)
    logits[0, :3] = 10.0
    loss = stroke_matching_loss(points, logits, target, valid)
    assert loss["coordinate_l1"].detach().item() < 1e-6
    assert float(loss["existence_bce"]) < 1e-3
    assert float(loss["matched_strokes"]) == 3.0

    # Reverse traversal of the target points should still cost zero when
    # reverse-orientation matching is enabled.
    reversed_target = target.clone()
    reversed_target[0, :3] = target[0, :3].flip(1)
    points2 = points.detach().clone().requires_grad_(True)
    loss_rev = stroke_matching_loss(points2, logits, reversed_target, valid)
    assert loss_rev["coordinate_l1"].detach().item() < 1e-6
    loss_no_rev = stroke_matching_loss(
        points2,
        logits,
        reversed_target,
        valid,
        weights=StrokeLossWeights(reverse_orientation=False),
    )
    assert float(loss_no_rev["coordinate_l1"]) > 0.05


def test_matching_loss_empty_targets_and_gradients() -> None:
    points = torch.rand(2, 10, 4, 2, requires_grad=True)
    logits = torch.randn(2, 10, requires_grad=True)
    targets = torch.zeros(2, 10, 4, 2)
    valid = torch.zeros(2, 10, dtype=torch.bool)
    out = stroke_matching_loss(points, logits, targets, valid)
    assert float(out["coordinate_l1"]) == 0.0
    assert float(out["matched_strokes"]) == 0.0
    assert float(out["existence_bce"]) > 0.0
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0

    points3 = torch.rand(2, 10, 4, 2, requires_grad=True)
    logits3 = torch.randn(2, 10, requires_grad=True)
    targets3 = torch.rand(2, 10, 4, 2)
    valid3 = torch.zeros(2, 10, dtype=torch.bool)
    valid3[0, :4] = True
    valid3[1, :2] = True
    out3 = stroke_matching_loss(points3, logits3, targets3, valid3)
    assert float(out3["matched_strokes"]) == 6.0
    assert torch.isfinite(out3["loss"])
    out3["loss"].backward()
    assert points3.grad is not None and float(points3.grad.abs().sum()) > 0.0
    assert logits3.grad is not None and float(logits3.grad.abs().sum()) > 0.0


def test_model_loss_on_generated_patch_batch_backpropagates() -> None:
    cfg = SyntheticPatchConfig(max_strokes=3)
    batch_np = collate_patches(
        [generate_patch(i, split="train", seed=1, config=cfg) for i in range(2)]
    )
    batch = patches_to_torch(batch_np)
    model = StrokePredictor(StrokeModelConfig())
    out = model(batch["line_map"])
    losses = stroke_matching_loss(
        out["points"], out["exist_logits"], batch["strokes"], batch["valid"]
    )
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
