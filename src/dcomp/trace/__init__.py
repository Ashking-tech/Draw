"""Stage 2 — trace: per-label masks -> rings (Potrace default, contours fallback)."""

from __future__ import annotations

import numpy as np

from dcomp.trace.base import Region, TracedRing
from dcomp.trace.contours import trace_mask_contours
from dcomp.trace.lineart import extract_line_mask as extract_line_mask
from dcomp.trace.lineart import trace_line_regions as trace_line_regions
from dcomp.trace.potrace import potrace_available, trace_mask_potrace
from dcomp.trace.topology import assign_topology
from dcomp.trace.xdog import extract_xdog_line_map as extract_xdog_line_map
from dcomp.trace.xdog import extract_xdog_line_mask as extract_xdog_line_mask


def _region_geometry(rings: list[TracedRing]) -> tuple[float, tuple[float, float, float, float]]:
    outer = sum(r.area_px for r in rings if r.role == "outer")
    holes = sum(r.area_px for r in rings if r.role == "hole")
    area = max(0.0, outer - holes)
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


def trace_regions(
    labels: np.ndarray,
    palette_lab: np.ndarray,
    palette_hex: list[str],
    *,
    backend: str = "potrace",
    turdsize: int = 2,
    alphamax: float = 1.334,
    opttolerance: float = 0.0,
    unit: int = 10,
) -> tuple[list[Region], list[str]]:
    """Trace every label into a Region in pixel coordinates.

    Returns ``(regions, warnings)``. A bad mask is dropped with a warning
    rather than aborting the run.
    """
    warnings: list[str] = []
    use_backend = backend
    if use_backend == "potrace" and not potrace_available():
        warnings.append("trace: potrace binary not found; falling back to contour backend")
        use_backend = "contour"
    if use_backend not in ("potrace", "contour"):
        raise ValueError(f"unknown trace backend: {use_backend!r}")

    regions: list[Region] = []
    for label in range(len(palette_hex)):
        mask = labels == label
        if not mask.any():
            continue
        region_id = f"r{label + 1:04d}"
        rings: list[TracedRing] = []
        if use_backend == "potrace":
            try:
                rings = trace_mask_potrace(
                    mask,
                    turdsize=turdsize,
                    alphamax=alphamax,
                    opttolerance=opttolerance,
                    unit=unit,
                )
            except Exception as exc:
                warnings.append(
                    f"trace[{region_id}]: potrace failed ({exc}); trying contour backend"
                )
                rings = []
        if not rings and use_backend == "potrace":
            try:
                rings = trace_mask_contours(mask)
            except Exception as exc:
                warnings.append(f"trace[{region_id}]: contour fallback failed ({exc})")
                rings = []
        elif use_backend == "contour":
            try:
                rings = trace_mask_contours(mask)
            except Exception as exc:
                warnings.append(f"trace[{region_id}]: contour backend failed ({exc})")
                rings = []

        if not rings:
            warnings.append(f"trace[{region_id}]: region dropped (no valid rings)")
            continue
        for idx, ring in enumerate(rings):
            ring.id = f"{region_id}/{idx:04d}"
        assign_topology(rings)
        area, bbox = _region_geometry(rings)
        if area <= 0:
            warnings.append(f"trace[{region_id}]: region dropped (zero area)")
            continue
        regions.append(
            Region(
                id=region_id,
                label=label,
                color_hex=palette_hex[label],
                color_lab=tuple(float(v) for v in palette_lab[label]),
                area_px=area,
                bbox_px=bbox,
                rings=rings,
            )
        )

    if not regions:
        raise RuntimeError("trace produced no regions")
    return regions, warnings
