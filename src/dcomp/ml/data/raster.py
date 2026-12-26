"""Fast OpenCV raster helpers for patch line maps and tests."""

from __future__ import annotations

import cv2
import numpy as np


def sample_cubic_np(points: np.ndarray, *, samples: int = 12) -> np.ndarray:
    """Sample one cubic (4, 2) into ``(samples, 2)`` normalized points."""
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    t = np.linspace(0.0, 1.0, int(samples), dtype=np.float32)[:, None]
    u = 1.0 - t
    return (u**3) * p[0] + 3 * (u**2) * t * p[1] + 3 * u * (t**2) * p[2] + (t**3) * p[3]


def render_cubics_cv2(
    segments: np.ndarray,
    *,
    height: int,
    width: int,
    valid: np.ndarray | None = None,
    line_width_px: float = 2.0,
    samples_per_segment: int = 12,
) -> np.ndarray:
    """Rasterize normalized ``(N, 4, 2)`` cubics to float32 ink coverage ``[0, 1]``."""
    segs = np.asarray(segments, dtype=np.float32)
    if segs.size == 0:
        return np.zeros((height, width), dtype=np.float32)
    segs = segs.reshape(-1, 4, 2)
    if valid is None:
        valid_mask = np.ones((len(segs),), dtype=bool)
    else:
        valid_mask = np.asarray(valid, dtype=bool).reshape(-1)
    canvas = np.zeros((height, width), dtype=np.uint8)
    thickness = max(1, int(round(float(line_width_px))))
    span_x = max(width - 1, 1)
    span_y = max(height - 1, 1)
    for stroke, is_valid in zip(segs, valid_mask, strict=True):
        if not is_valid:
            continue
        pts_norm = sample_cubic_np(stroke, samples=samples_per_segment)
        pts = np.empty_like(pts_norm)
        pts[:, 0] = np.round(pts_norm[:, 0] * span_x).astype(np.int32)
        pts[:, 1] = np.round(pts_norm[:, 1] * span_y).astype(np.int32)
        cv2.polylines(
            canvas,
            [pts.astype(np.int32)],
            isClosed=False,
            color=255,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    return canvas.astype(np.float32) / 255.0


__all__ = ["render_cubics_cv2", "sample_cubic_np"]
