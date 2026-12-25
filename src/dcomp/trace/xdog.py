"""XDoG line-map extraction (continuous ink coverage, plan.md Phase 3).

Unlike the classic Canny mask, this returns a soft ink coverage map in [0, 1]
suitable as model input.  Dark lines on light backgrounds become values near 1;
flat background becomes 0.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_xdog_line_map(
    rgb: np.ndarray,
    *,
    sigma: float = 1.2,
    k: float = 1.6,
    tau: float = 1.0,
    epsilon: float = 0.0,
    phi: float = 40.0,
) -> np.ndarray:
    """Return an XDoG ink coverage map ``float32 (H, W)`` in ``[0, 1]``.

    rgb: uint8 HxWx3 RGB image.  Defaults (tau=1.0, epsilon=0.0) keep flat
    regions white and turn dark edges/lines into soft ink; lower ``phi`` or
    raise ``sigma`` for cleaner, thicker lines.
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("extract_xdog_line_map expects an HxWx3 RGB array")
    if sigma <= 0 or k <= 1.0:
        raise ValueError("xdog requires sigma > 0 and k > 1")
    if phi <= 0:
        raise ValueError("xdog requires phi > 0")
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(gray, (0, 0), float(sigma))
    g2 = cv2.GaussianBlur(gray, (0, 0), float(sigma * k))
    dog = g1 - float(tau) * g2
    thresholded = np.where(
        dog >= float(epsilon),
        1.0,
        1.0 + np.tanh(float(phi) * (dog - float(epsilon))),
    ).astype(np.float32)
    ink = np.clip(1.0 - thresholded, 0.0, 1.0).astype(np.float32)
    return ink


def extract_xdog_line_mask(
    rgb: np.ndarray, *, threshold: float = 0.25, **kwargs: float
) -> np.ndarray:
    """Boolean XDoG line mask (ink >= threshold)."""
    return extract_xdog_line_map(rgb, **kwargs) >= float(threshold)


__all__ = ["extract_xdog_line_map", "extract_xdog_line_mask"]
