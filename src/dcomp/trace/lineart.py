"""Classic line-art extraction: image -> thin line mask -> traced rings.

M4.0 baseline before the learned stroke predictor.  The mask defaults to
Canny edges (works on colored anime frames) with an Otsu dark-mask fallback
for flat images; a positive ``threshold`` uses a fixed darkness cutoff.
"""

from __future__ import annotations

import cv2
import numpy as np

from dcomp.trace.base import Region, TracedRing
from dcomp.trace.contours import trace_mask_contours
from dcomp.trace.potrace import potrace_available, trace_mask_potrace
from dcomp.trace.topology import assign_topology


def extract_line_mask(rgb: np.ndarray, *, threshold: int = 0) -> np.ndarray:
    """Return a boolean line mask for an RGB uint8 image."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("extract_line_mask expects an HxWx3 RGB array")
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if threshold > 0:
        return gray < int(threshold)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = cv2.Canny(blurred, 50, 150) > 0
    if mask.any():
        return mask
    # Flat / low-contrast inputs: fall back to an automatic dark-pixel split.
    otsu, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    del otsu
    return dark > 0


def _line_region_geometry(
    rings: list[TracedRing],
) -> tuple[float, tuple[float, float, float, float]]:
    area = sum(ring.area_px for ring in rings)
    xs: list[float] = []
    ys: list[float] = []
    for ring in rings:
        if ring.role != "outer":
            continue
        for x, y in ring.vertices:
            xs.append(x)
            ys.append(y)
    if not xs:
        for ring in rings:
            for x, y in ring.vertices:
                xs.append(x)
                ys.append(y)
    if not xs:
        return 0.0, (0.0, 0.0, 0.0, 0.0)
    return area, (min(xs), min(ys), max(xs), max(ys))


def trace_line_regions(
    rgb: np.ndarray,
    *,
    threshold: int = 0,
    backend: str = "potrace",
) -> tuple[list[Region], np.ndarray, list[str]]:
    """Extract a line mask and trace it into one monochrome Region.

    Returns ``(regions, mask, warnings)``.
    """
    mask = extract_line_mask(rgb, threshold=threshold)
    warnings: list[str] = []
    if not mask.any():
        raise RuntimeError("line extraction produced an empty mask")

    use_backend = backend
    if use_backend == "potrace" and not potrace_available():
        warnings.append("line trace: potrace binary not found; falling back to contour backend")
        use_backend = "contour"
    if use_backend not in ("potrace", "contour"):
        raise ValueError(f"unknown trace backend: {use_backend!r}")

    rings: list[TracedRing] = []
    if use_backend == "potrace":
        try:
            rings = trace_mask_potrace(mask)
        except Exception as exc:  # noqa: BLE001 - backend fallback is a contract
            warnings.append(f"line trace: potrace failed ({exc}); trying contour backend")
            rings = []
        if not rings:
            try:
                rings = trace_mask_contours(mask)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"line trace: contour fallback failed ({exc})")
                rings = []
    else:
        try:
            rings = trace_mask_contours(mask)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"line trace: contour backend failed ({exc})")
            rings = []

    if not rings:
        raise RuntimeError("line trace produced no valid rings")

    for idx, ring in enumerate(rings):
        ring.id = f"r0001/{idx:04d}"
    assign_topology(rings)
    area, bbox = _line_region_geometry(rings)
    region = Region(
        id="r0001",
        label=0,
        color_hex="#000000",
        color_lab=(0.0, 0.0, 0.0),
        area_px=area,
        bbox_px=bbox,
        rings=rings,
    )
    return [region], mask, warnings
