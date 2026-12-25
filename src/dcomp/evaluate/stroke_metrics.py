"""Stroke-JSON scoring: symmetric Chamfer + precision/recall at 1–2 px."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from dcomp.ir.strokes import StrokeDocument, load_strokes
from dcomp.trace.lineart import extract_line_mask


@dataclass(frozen=True)
class StrokeScore:
    chamfer_distance_px: float
    precision_at_1px: float
    recall_at_1px: float
    f1_at_1px: float
    precision_at_2px: float
    recall_at_2px: float
    f1_at_2px: float
    stroke_count: int
    render_ms: float
    image_width: int
    image_height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mask_from_array(arr: np.ndarray, *, threshold: float) -> np.ndarray:
    if arr.dtype == bool:
        return arr.copy()
    values = arr.astype(np.float32)
    if float(values.max(initial=0.0)) <= 1.0:
        return values > float(threshold)
    return (values / 255.0) > float(threshold)


def target_line_mask(
    target: str | Path | Image.Image | np.ndarray,
    *,
    height: int,
    width: int,
    threshold: float = 0.25,
) -> np.ndarray:
    """Load a target line mask.

    RGB images use the classic line extraction (Canny/Otsu).  A 2-D array is
    treated as ink intensity (higher = more ink) and thresholded.
    """
    if isinstance(target, np.ndarray):
        arr = target
        if arr.ndim == 2:
            if arr.shape != (height, width):
                raise ValueError(
                    f"target mask shape {arr.shape} != stroke document shape {(height, width)}"
                )
            return _mask_from_array(arr, threshold=threshold)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            rgb = np.asarray(arr[..., :3], dtype=np.uint8)
        else:
            raise ValueError("target array must be HxW or HxWx3")
    else:
        if isinstance(target, Image.Image):
            image = target.convert("RGB")
        else:
            with Image.open(target) as opened:
                image = opened.convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)

    if rgb.shape[:2] != (height, width):
        raise ValueError(
            f"target image shape {rgb.shape[:2]} != stroke document shape {(height, width)}"
        )
    return extract_line_mask(rgb)


def _mean_distance(mask: np.ndarray, reference: np.ndarray, diagonal: float) -> float:
    if not mask.any():
        return 0.0 if not reference.any() else diagonal
    if not reference.any():
        return diagonal
    dist = cv2.distanceTransform((~reference).astype(np.uint8), cv2.DIST_L2, 3)
    return float(dist[mask].mean())


def _symmetric_chamfer(pred: np.ndarray, target: np.ndarray, *, height: int, width: int) -> float:
    if not pred.any() and not target.any():
        return 0.0
    diagonal = float(math.hypot(height, width))
    if not pred.any() or not target.any():
        return diagonal
    return 0.5 * (_mean_distance(pred, target, diagonal) + _mean_distance(target, pred, diagonal))


def _precision_recall(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    tolerance_px: float,
) -> tuple[float, float, float]:
    radius = max(1, int(math.ceil(float(tolerance_px))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    target_d = cv2.dilate(target.astype(np.uint8), kernel) > 0
    pred_d = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    pred_count = int(pred.sum())
    target_count = int(target.sum())
    if pred_count == 0 and target_count == 0:
        return 1.0, 1.0, 1.0
    precision = float((pred & target_d).sum()) / pred_count if pred_count else 0.0
    recall = float((target & pred_d).sum()) / target_count if target_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def score_rendered_mask(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    *,
    stroke_count: int,
    render_ms: float,
) -> StrokeScore:
    """Score a predicted binary ink mask against a target line mask."""
    if pred_mask.shape != target_mask.shape:
        raise ValueError(f"mask shape mismatch: {pred_mask.shape} vs {target_mask.shape}")
    height, width = pred_mask.shape
    chamfer = _symmetric_chamfer(pred_mask, target_mask, height=height, width=width)
    p1, r1, f1_1 = _precision_recall(pred_mask, target_mask, tolerance_px=1.0)
    p2, r2, f1_2 = _precision_recall(pred_mask, target_mask, tolerance_px=2.0)
    return StrokeScore(
        chamfer_distance_px=chamfer,
        precision_at_1px=p1,
        recall_at_1px=r1,
        f1_at_1px=f1_1,
        precision_at_2px=p2,
        recall_at_2px=r2,
        f1_at_2px=f1_2,
        stroke_count=int(stroke_count),
        render_ms=float(render_ms),
        image_width=int(width),
        image_height=int(height),
    )


def score_stroke_document(
    doc: StrokeDocument,
    target: str | Path | Image.Image | np.ndarray,
    *,
    stroke_width: float = 1.5,
    ink_threshold: float = 0.25,
) -> StrokeScore:
    """Render strokes with the canonical rasterizer and score against target."""
    from dcomp.render.strokes import rasterize_stroke_document

    height, width = int(doc.image_height), int(doc.image_width)
    target_mask = target_line_mask(target, height=height, width=width)
    start = time.perf_counter()
    coverage = rasterize_stroke_document(doc, height=height, width=width, stroke_width=stroke_width)
    render_ms = (time.perf_counter() - start) * 1000.0
    pred_mask = coverage >= float(ink_threshold)
    return score_rendered_mask(
        pred_mask,
        target_mask,
        stroke_count=len(doc.strokes),
        render_ms=render_ms,
    )


def score_stroke_file(
    strokes_path: str | Path,
    target: str | Path | Image.Image | np.ndarray,
    *,
    stroke_width: float = 1.5,
    ink_threshold: float = 0.25,
) -> StrokeScore:
    doc = load_strokes(strokes_path)
    return score_stroke_document(
        doc,
        target,
        stroke_width=stroke_width,
        ink_threshold=ink_threshold,
    )


__all__ = [
    "StrokeScore",
    "score_rendered_mask",
    "score_stroke_document",
    "score_stroke_file",
    "target_line_mask",
]
