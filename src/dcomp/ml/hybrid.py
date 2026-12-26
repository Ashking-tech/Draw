"""Hybrid classical-candidate pipeline: generate strong cubics, prune by coverage.

The classical skeleton/cubic fitter supplies high-quality candidates. A greedy
coverage selector ranks them by how much *new* target ink each cubic explains,
so every prefix (cap 50/100/...) keeps the visually most useful curves. This is
the training-free baseline for the learned candidate-scoring hybrid.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from dcomp.fit.classical import (
    ClassicalBaselineConfig,
    vectorize_classical_line_map,
)
from dcomp.fit.cubic import sample_cubic_curve
from dcomp.ir.strokes import StrokeDocument


@dataclass(frozen=True)
class HybridConfig:
    line_threshold: float = 0.35
    tolerance_px: float = 1.5
    min_component_px: int = 12
    min_stroke_length_px: float = 4.0
    smooth_sigma_px: float = 1.0
    resample_step_px: float = 1.5
    max_depth: int = 10
    target_threshold: float = 0.25
    raster_thickness: int = 2
    samples: int = 24
    max_strokes: int | None = None
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _candidate_masks(
    strokes: list[np.ndarray],
    *,
    height: int,
    width: int,
    thickness: int,
    samples: int,
) -> np.ndarray:
    canvas = np.zeros((len(strokes), height, width), dtype=np.uint8)
    for index, controls in enumerate(strokes):
        curve = sample_cubic_curve(controls, samples=samples)
        pts = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas[index],
            [pts],
            False,
            1,
            thickness=int(thickness),
            lineType=cv2.LINE_8,
        )
    return canvas.reshape(len(strokes), -1) > 0


def _popcount_rows(packed: np.ndarray) -> np.ndarray:
    return _POPCOUNT[np.bitwise_and(packed[0], packed[1])].sum(axis=1, dtype=np.int64)


def vectorize_hybrid_line_map(
    line_map: np.ndarray,
    *,
    config: HybridConfig | None = None,
    classical_config: ClassicalBaselineConfig | None = None,
) -> StrokeDocument:
    """Classical candidates -> greedy coverage-ranked strokes (prefix-optimal)."""
    cfg = config if config is not None else HybridConfig()
    arr = np.asarray(line_map, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("line_map must be a non-empty 2-D array")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    base_cfg = classical_config or ClassicalBaselineConfig(
        line_threshold=cfg.line_threshold,
        tolerance_px=cfg.tolerance_px,
        min_component_px=cfg.min_component_px,
        min_stroke_length_px=cfg.min_stroke_length_px,
        smooth_sigma_px=cfg.smooth_sigma_px,
        resample_step_px=cfg.resample_step_px,
        max_depth=cfg.max_depth,
        max_strokes=None,
    )
    if base_cfg.max_strokes is not None:
        base_cfg = ClassicalBaselineConfig(
            line_threshold=base_cfg.line_threshold,
            tolerance_px=base_cfg.tolerance_px,
            min_component_px=base_cfg.min_component_px,
            min_stroke_length_px=base_cfg.min_stroke_length_px,
            smooth_sigma_px=base_cfg.smooth_sigma_px,
            resample_step_px=base_cfg.resample_step_px,
            max_depth=base_cfg.max_depth,
            max_strokes=None,
        )
    classical = vectorize_classical_line_map(arr, config=base_cfg)
    if not classical.strokes:
        return StrokeDocument(image_width=width, image_height=height, strokes=[])

    controls_list = [
        np.asarray(stroke.points, dtype=np.float64).reshape(4, 2)
        for stroke in classical.strokes
    ]
    masks = _candidate_masks(
        controls_list,
        height=height,
        width=width,
        thickness=cfg.raster_thickness,
        samples=cfg.samples,
    )
    packed = np.packbits(masks, axis=1)
    target = (arr >= float(cfg.target_threshold)).reshape(1, -1)
    uncovered = np.packbits(target, axis=1)
    gains = _POPCOUNT[np.bitwise_and(packed, uncovered)].sum(axis=1, dtype=np.int64)
    n = masks.shape[0]
    selected: list[int] = []
    available = np.ones(n, dtype=bool)
    limit = n if cfg.max_strokes is None else min(int(cfg.max_strokes), n)
    for _ in range(limit):
        masked_gains = np.where(available, gains, -1)
        best = int(np.argmax(masked_gains))
        if masked_gains[best] <= 0:
            break
        selected.append(best)
        available[best] = False
        covered = packed[best] & uncovered[0]
        uncovered[0] &= ~covered
        gains -= _POPCOUNT[np.bitwise_and(packed, covered[None, :])].sum(axis=1, dtype=np.int64)
    if not selected:
        # Fallback: length order from the classical fitter.
        selected = list(range(min(limit, n)))
    elif cfg.max_strokes is None:
        # Append remaining candidates by length so larger caps still use them.
        remaining = [i for i in range(n) if i not in set(selected)]
        remaining.sort(
            key=lambda i: -float(
                np.linalg.norm(np.diff(sample_cubic_curve(controls_list[i], samples=12), axis=0), axis=1).sum()
            )
        )
        selected.extend(remaining)
    selected = selected[:limit] if cfg.max_strokes is not None else selected
    stroke_lists = [
        [[float(p[0]), float(p[1])] for p in controls_list[i]] for i in selected
    ]
    return StrokeDocument.from_strokes(
        stroke_lists, image_width=width, image_height=height
    )


__all__ = ["HybridConfig", "vectorize_hybrid_line_map"]
