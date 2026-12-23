"""Optional denoise passes for preprocess."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def denoise_image(
    image: Image.Image, *, sigma_color: float = 25.0, sigma_space: float = 25.0
) -> Image.Image:
    """Edge-preserving bilateral denoise. Returns an RGB image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = cv2.bilateralFilter(rgb, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return Image.fromarray(out, mode="RGB")
