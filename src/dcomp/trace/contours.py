"""Fallback trace backend: raw OpenCV contours as line rings."""

from __future__ import annotations

import cv2
import numpy as np

from dcomp.trace.base import TracedRing, TracedSegment


def trace_mask_contours(mask: np.ndarray) -> list[TracedRing]:
    """Find contours of a boolean mask and return closed line rings."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not binary.any():
        return []
    padded = np.pad(binary, 1, mode="constant", constant_values=False)
    contours, _ = cv2.findContours(
        (padded.astype(np.uint8) * 255), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    rings: list[TracedRing] = []
    for idx, contour in enumerate(contours):
        pts = contour.reshape(-1, 2).astype(np.float64) - 1.0
        if len(pts) < 3:
            continue
        vertices = [(float(x), float(y)) for x, y in pts]
        # Drop an explicitly repeated closing point if OpenCV returned one.
        if (
            len(vertices) > 3
            and np.hypot(vertices[0][0] - vertices[-1][0], vertices[0][1] - vertices[-1][1]) < 1e-9
        ):
            vertices.pop()
        n = len(vertices)
        if n < 3:
            continue
        segments = [TracedSegment("line", i, (i + 1) % n) for i in range(n)]
        ring = TracedRing(
            id=f"tmp{idx}",
            role="outer",
            parent=None,
            closed=True,
            area_px=0.0,
            vertices=vertices,
            segments=segments,
            sampled=list(vertices),
        )
        rings.append(ring)
    return rings
