"""Line-art fidelity metrics (M4.0).

Reference edges are extracted with the same line-mask baseline used by the
classic line pipeline; a rendered graph is compared through its ink mask.
Tolerance-based precision/recall/F1 and dilated IoU tolerate small sub-pixel
placement differences, while Chamfer distance reports mean pixel error.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dcomp.evaluate.metrics import ssim
from dcomp.trace.lineart import extract_line_mask


@dataclass(frozen=True)
class LineMetrics:
    stroke_precision: float
    stroke_recall: float
    stroke_f1: float
    dilated_edge_iou: float
    chamfer_distance_px: float
    grayscale_ssim: float
    edge_ssim: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _rgb_array(value: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
    elif isinstance(value, Image.Image):
        arr = np.asarray(value.convert("RGB"))
    else:
        with Image.open(value) as image:
            arr = np.asarray(image.convert("RGB"))
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an RGB image array of shape (H, W, 3)")
    return arr.astype(np.uint8, copy=False)


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _ink_mask(rgb: np.ndarray, *, ink_threshold: int = 200) -> np.ndarray:
    return _gray(rgb) < int(ink_threshold)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1) > 0


def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        height, width = a.shape
        return float(np.hypot(height, width))
    dist_to_b = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_a = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
    return float((dist_to_b[a].mean() + dist_to_a[b].mean()) * 0.5)


def compute_line_metrics(
    reference: str | Path | Image.Image | np.ndarray,
    render: str | Path | Image.Image | np.ndarray,
    *,
    tolerance_px: float = 1.5,
) -> LineMetrics:
    ref = _rgb_array(reference)
    out = _rgb_array(render)
    if ref.shape != out.shape:
        raise ValueError(f"image shape mismatch: {ref.shape} vs {out.shape}")

    target = extract_line_mask(ref)
    ink = _ink_mask(out)
    radius = max(0, int(np.ceil(float(tolerance_px))))
    target_dilated = _dilate(target, radius)
    ink_dilated = _dilate(ink, radius)

    target_count = int(target.sum())
    ink_count = int(ink.sum())
    if target_count == 0 and ink_count == 0:
        precision = recall = f1 = 1.0
    else:
        precision = float((ink & target_dilated).sum()) / ink_count if ink_count else 0.0
        recall = float((target & ink_dilated).sum()) / target_count if target_count else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    union = int((target_dilated | ink_dilated).sum())
    if union == 0:
        dilated_iou = 1.0 if target_count == 0 and ink_count == 0 else 0.0
    else:
        dilated_iou = float((target_dilated & ink_dilated).sum()) / union

    gray_ref = _gray(ref)
    gray_out = _gray(out)
    gray_ssim = float(
        ssim(
            np.stack([gray_ref, gray_ref, gray_ref], axis=-1),
            np.stack([gray_out, gray_out, gray_out], axis=-1),
        )
    )
    edge_ssim = float(
        ssim(
            np.stack([target.astype(np.uint8) * 255] * 3, axis=-1),
            np.stack([ink.astype(np.uint8) * 255] * 3, axis=-1),
        )
    )
    return LineMetrics(
        stroke_precision=precision,
        stroke_recall=recall,
        stroke_f1=f1,
        dilated_edge_iou=dilated_iou,
        chamfer_distance_px=_chamfer(target, ink),
        grayscale_ssim=gray_ssim,
        edge_ssim=edge_ssim,
    )
