"""Image fidelity metrics for dcomp reconstructions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

_MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


@dataclass(frozen=True)
class Metrics:
    ssim: float
    ms_ssim: float
    boundary_iou: float
    delta_e_mean: float
    seam_delta_e: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _as_rgb(value: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, Image.Image):
        arr = np.asarray(value.convert("RGB"))
    else:
        with Image.open(value) as image:
            arr = np.asarray(image.convert("RGB"))
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("expected an RGB image array of shape (H, W, 3)")
    return arr.astype(np.uint8, copy=False)


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    min_dim = min(a.shape[0], a.shape[1])
    if min_dim < 11:
        win = min_dim if min_dim % 2 == 1 else min_dim - 1
        win = max(3, win)
    else:
        win = 11
    return float(
        structural_similarity(
            a,
            b,
            channel_axis=2,
            data_range=255,
            win_size=win,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def ssim(
    a: str | Path | Image.Image | np.ndarray, b: str | Path | Image.Image | np.ndarray
) -> float:
    arr_a = _as_rgb(a)
    arr_b = _as_rgb(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"image shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    return _ssim(arr_a, arr_b)


def ms_ssim(
    a: str | Path | Image.Image | np.ndarray,
    b: str | Path | Image.Image | np.ndarray,
) -> float:
    """Multi-scale SSIM approximation (weighted mean SSIM across scales)."""
    arr_a = _as_rgb(a)
    arr_b = _as_rgb(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"image shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    scores: list[float] = []
    cur_a, cur_b = arr_a, arr_b
    for level in range(len(_MS_SSIM_WEIGHTS)):
        scores.append(_ssim(cur_a, cur_b))
        if level == len(_MS_SSIM_WEIGHTS) - 1:
            break
        if min(cur_a.shape[0], cur_a.shape[1]) < 32:
            break
        size = (
            max(1, (cur_a.shape[1] + 1) // 2),
            max(1, (cur_a.shape[0] + 1) // 2),
        )
        cur_a = cv2.resize(cur_a, size, interpolation=cv2.INTER_AREA)
        cur_b = cv2.resize(cur_b, size, interpolation=cv2.INTER_AREA)
    used_weights = np.asarray(_MS_SSIM_WEIGHTS[: len(scores)], dtype=np.float64)
    used_weights = used_weights / used_weights.sum()
    return float(np.clip(np.dot(scores, used_weights), -1.0, 1.0))


def _edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(edges, kernel, iterations=1)


def boundary_iou(
    a: str | Path | Image.Image | np.ndarray,
    b: str | Path | Image.Image | np.ndarray,
) -> float:
    arr_a = _as_rgb(a)
    arr_b = _as_rgb(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"image shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    edges_a = _edge_map(arr_a) > 0
    edges_b = _edge_map(arr_b) > 0
    union = int(np.logical_or(edges_a, edges_b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(edges_a, edges_b).sum())
    return float(inter / union)


def _delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lab_a = rgb2lab(a)
    lab_b = rgb2lab(b)
    return deltaE_ciede2000(lab_a, lab_b)


def color_delta_e(
    a: str | Path | Image.Image | np.ndarray,
    b: str | Path | Image.Image | np.ndarray,
) -> tuple[float, float]:
    """Return (mean ΔE over flat interiors, seam ΔE along reference edges)."""
    arr_a = _as_rgb(a)
    arr_b = _as_rgb(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"image shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    de = _delta_e(arr_a, arr_b)

    gray = cv2.cvtColor(arr_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    flat = magnitude <= 8.0
    if not flat.any():
        flat = np.ones_like(magnitude, dtype=bool)
    mean_de = float(de[flat].mean())

    edges = cv2.Canny(cv2.cvtColor(arr_a, cv2.COLOR_RGB2GRAY), 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    seam_mask = cv2.dilate(edges, kernel, iterations=1) > 0
    seam_de = float(de[seam_mask].mean()) if seam_mask.any() else mean_de
    return mean_de, seam_de


def compute_metrics(
    reference: str | Path | Image.Image | np.ndarray,
    render: str | Path | Image.Image | np.ndarray,
) -> Metrics:
    ref = _as_rgb(reference)
    out = _as_rgb(render)
    if ref.shape != out.shape:
        raise ValueError(f"image shape mismatch: {ref.shape} vs {out.shape}")
    mean_de, seam_de = color_delta_e(ref, out)
    return Metrics(
        ssim=_ssim(ref, out),
        ms_ssim=ms_ssim(ref, out),
        boundary_iou=boundary_iou(ref, out),
        delta_e_mean=mean_de,
        seam_delta_e=seam_de,
    )


def metrics_from_paths(reference: str | Path, render: str | Path) -> dict[str, Any]:
    return compute_metrics(reference, render).to_dict()
