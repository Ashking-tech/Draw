"""sRGB <-> CIELAB helpers and perceptual color distance (ΔE76)."""

from __future__ import annotations

import numpy as np
from skimage.color import lab2rgb, rgb2lab


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """uint8/float RGB array (..., 3) in [0, 255] -> Lab float64."""
    arr = rgb.astype(np.float64)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return rgb2lab(arr)


def lab_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    """Lab array (..., 3) -> uint8 RGB in [0, 255]."""
    rgb = lab2rgb(lab) if np.asarray(lab).size else lab
    return np.clip(np.rint(np.asarray(rgb) * 255.0), 0, 255).astype(np.uint8)


def delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    """Euclidean distance in Lab (ΔE76)."""
    return np.linalg.norm(
        np.asarray(lab_a, dtype=np.float64) - np.asarray(lab_b, dtype=np.float64), axis=-1
    )


def lab_to_hex(lab: np.ndarray) -> str:
    r, g, b = lab_to_rgb_u8(np.asarray(lab, dtype=np.float64).reshape(1, 3))[0]
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"
