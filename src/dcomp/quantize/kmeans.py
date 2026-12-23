"""Stage 1 — quantize: Lab k-means palette + labels, then cleanup."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dcomp.quantize.cleanup import cleanup_labels
from dcomp.quantize.lab import lab_to_hex, rgb_to_lab


@dataclass
class QuantizeResult:
    labels: np.ndarray  # H x W uint8, values are palette indices
    palette_lab: np.ndarray  # k x 3 float64
    palette_hex: list[str]
    palette_area_px: list[int]


def _kmeans_centers(pixels: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    max_samples = 50_000
    n = len(pixels)
    if n > max_samples:
        stride = int(np.ceil(n / max_samples))
        sample = pixels[::stride].astype(np.float32)
        # Deterministic offset to avoid only sampling the first row pattern.
        offset = int(rng.integers(0, stride)) if stride > 1 else 0
        sample = pixels[offset::stride].astype(np.float32)
        if len(sample) > max_samples:
            sample = sample[:max_samples]
        if len(sample) < k:
            sample = pixels.astype(np.float32)
    else:
        sample = pixels.astype(np.float32)

    unique = np.unique(sample.reshape(-1, 3), axis=0)
    k_eff = int(min(k, len(unique)))
    if k_eff <= 1:
        return sample.mean(axis=0, keepdims=True).astype(np.float64)

    cv2.setRNGSeed(int(seed))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(
        sample,
        k_eff,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )
    return centers.astype(np.float64)


def _assign(pixels: np.ndarray, centers: np.ndarray, *, chunk: int = 65_536) -> np.ndarray:
    out = np.empty(len(pixels), dtype=np.uint8)
    for start in range(0, len(pixels), chunk):
        part = pixels[start : start + chunk].astype(np.float32)
        dists = ((part[:, None, :] - centers[None, :, :].astype(np.float32)) ** 2).sum(axis=2)
        out[start : start + len(part)] = dists.argmin(axis=1).astype(np.uint8)
    return out


def quantize(image: np.ndarray, *, k: int = 12, seed: int = 0) -> QuantizeResult:
    """Quantize an RGB uint8 image to <= k perceptually chosen flat colors."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("quantize expects an RGB image")
    h, w = image.shape[:2]
    lab = rgb_to_lab(image).reshape(-1, 3)

    centers = _kmeans_centers(lab, k=k, seed=seed)
    labels = _assign(lab, centers).reshape(h, w)

    labels, centers = cleanup_labels(labels, centers, lab.reshape(h, w, 3), seed=seed)

    # Sort palette by ascending luminance so background-like colors draw first.
    order = np.argsort(centers[:, 0], kind="stable")
    remap = np.empty(len(order), dtype=np.uint8)
    remap[order] = np.arange(len(order), dtype=np.uint8)
    labels = remap[labels]
    centers = centers[order]

    hexes = [lab_to_hex(c) for c in centers]
    areas = [int((labels == i).sum()) for i in range(len(centers))]
    return QuantizeResult(
        labels=labels.astype(np.uint8),
        palette_lab=centers,
        palette_hex=hexes,
        palette_area_px=areas,
    )
