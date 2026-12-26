"""Hungarian stroke matching loss: control-point L1 + existence BCE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class StrokeLossWeights:
    coordinate: float = 1.0
    existence: float = 1.0
    existence_pos_weight: float = 1.0
    reverse_orientation: bool = True
    curve_samples: int = 0


def _sample_cubics(points: torch.Tensor, samples: int) -> torch.Tensor:
    """Sample ``(B, K, 4, 2)`` cubic control points into ``(B, K, samples, 2)``."""
    if samples < 2:
        raise ValueError("curve_samples must be >= 2")
    t = torch.linspace(0.0, 1.0, samples, dtype=points.dtype, device=points.device)
    t = t.view(1, 1, samples, 1)
    u = 1.0 - t
    p0 = points[:, :, 0:1, :]
    p1 = points[:, :, 1:2, :]
    p2 = points[:, :, 2:3, :]
    p3 = points[:, :, 3:4, :]
    return (u**3) * p0 + 3 * (u**2) * t * p1 + 3 * u * (t**2) * p2 + (t**3) * p3


def stroke_matching_loss(
    points: torch.Tensor,
    exist_logits: torch.Tensor,
    target_points: torch.Tensor,
    target_valid: torch.Tensor,
    *,
    weights: StrokeLossWeights | None = None,
) -> dict[str, torch.Tensor]:
    """Match predictions to targets with Hungarian matching, then apply L1+BCE.

    Shapes:
      points ``(B, K, 4, 2)``, exist_logits ``(B, K)``,
      target_points ``(B, K, 4, 2)``, target_valid ``(B, K)`` bool.
    Each target stroke can be matched in either traversal orientation
    (``p0,c1,c2,p3`` or ``p3,c2,c1,p0``); the cheaper L1 orientation wins.
    """
    w = weights or StrokeLossWeights()
    if w.curve_samples not in (0,) and w.curve_samples < 2:
        raise ValueError("curve_samples must be 0 or >= 2")
    if points.ndim != 4 or points.shape[-2:] != (4, 2):
        raise ValueError(f"points must be (B, K, 4, 2); got {tuple(points.shape)}")
    batch, queries = points.shape[:2]
    if exist_logits.shape != (batch, queries):
        raise ValueError(
            f"exist_logits must be {(batch, queries)}; got {tuple(exist_logits.shape)}"
        )
    if target_points.shape != (batch, queries, 4, 2):
        raise ValueError(
            f"target_points must be {(batch, queries, 4, 2)}; got {tuple(target_points.shape)}"
        )
    if target_valid.shape != (batch, queries):
        raise ValueError(
            f"target_valid must be {(batch, queries)}; got {tuple(target_valid.shape)}"
        )
    target_valid = target_valid.to(dtype=torch.bool)

    if w.curve_samples >= 2:
        pred_flat = _sample_cubics(points, w.curve_samples).reshape(batch, queries, -1)
        target_flat = _sample_cubics(target_points, w.curve_samples).reshape(batch, queries, -1)
        target_rev = _sample_cubics(target_points.flip(2), w.curve_samples).reshape(
            batch, queries, -1
        )
    else:
        pred_flat = points.reshape(batch, queries, 8)
        target_flat = target_points.reshape(batch, queries, 8)
        target_rev = target_points.flip(2).reshape(batch, queries, 8)

    normal = torch.abs(pred_flat[:, :, None, :] - target_flat[:, None, :, :]).mean(dim=-1)
    if w.reverse_orientation:
        reversed_l1 = torch.abs(pred_flat[:, :, None, :] - target_rev[:, None, :, :]).mean(dim=-1)
    else:
        reversed_l1 = normal

    pair_cost = normal
    if w.reverse_orientation:
        pair_cost = torch.minimum(normal, reversed_l1)
    # Dummy/invalid target columns have zero matching cost: because the cost
    # matrix is square K x K, all valid target columns are still assigned.
    pair_cost = pair_cost * target_valid[:, None, :].to(pair_cost.dtype)

    existence_target = torch.zeros_like(exist_logits)
    coord_loss = points.sum() * 0.0
    matched = 0

    with torch.no_grad():
        cost_np = pair_cost.detach().cpu().numpy()
        normal_np = normal.detach().cpu().numpy()
        reversed_np = reversed_l1.detach().cpu().numpy()
        valid_np = target_valid.detach().cpu().numpy()
        assignments: list[list[tuple[int, int, bool]]] = []
        for b in range(batch):
            rows, cols = linear_sum_assignment(cost_np[b])
            sample_assignments: list[tuple[int, int, bool]] = []
            for row, col in zip(rows, cols, strict=True):
                if not bool(valid_np[b, col]):
                    continue
                use_reversed = bool(w.reverse_orientation) and (
                    reversed_np[b, row, col] < normal_np[b, row, col]
                )
                sample_assignments.append((int(row), int(col), use_reversed))
            assignments.append(sample_assignments)

    for b, sample_assignments in enumerate(assignments):
        for row, col, use_reversed in sample_assignments:
            if use_reversed:
                coord_loss = coord_loss + reversed_l1[b, row, col]
            else:
                coord_loss = coord_loss + normal[b, row, col]
            existence_target[b, row] = 1.0
            matched += 1
    coord_loss = coord_loss / max(1, matched)

    if w.existence_pos_weight != 1.0:
        pos_weight = torch.tensor(
            float(w.existence_pos_weight), dtype=exist_logits.dtype, device=exist_logits.device
        )
        bce = F.binary_cross_entropy_with_logits(
            exist_logits, existence_target, pos_weight=pos_weight, reduction="mean"
        )
    else:
        bce = F.binary_cross_entropy_with_logits(exist_logits, existence_target, reduction="mean")
    total = float(w.coordinate) * coord_loss + float(w.existence) * bce
    return {
        "loss": total,
        "coordinate_l1": coord_loss,
        "existence_bce": bce,
        "matched_strokes": exist_logits.new_tensor(float(matched)),
    }


__all__ = ["StrokeLossWeights", "stroke_matching_loss"]
