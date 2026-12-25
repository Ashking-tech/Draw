"""Pixel <-> graph coordinate transforms.

Graph coordinates are y-up with the origin at the image centre; pixel
coordinates are y-down with the origin at the image top-left.
"""

from __future__ import annotations

from dcomp.ir.model import CoordinateSystem, ViewBounds


def px_to_graph(x_px: float, y_px: float, cs: CoordinateSystem) -> tuple[float, float]:
    """Convert one pixel coordinate to graph units."""
    origin_x, origin_y = cs.origin_px
    return ((x_px - origin_x) * cs.units_per_px, (origin_y - y_px) * cs.units_per_px)


def graph_to_px(x: float, y: float, cs: CoordinateSystem) -> tuple[float, float]:
    """Invert :func:`px_to_graph`."""
    origin_x, origin_y = cs.origin_px
    return (x / cs.units_per_px + origin_x, origin_y - y / cs.units_per_px)


def coordinate_system_for_image(width_px: int, height_px: int) -> CoordinateSystem:
    """Graph units: longest image side spans 10 units, origin at image centre."""
    if width_px < 1 or height_px < 1:
        raise ValueError("image dimensions must be >= 1")
    units_per_px = 10.0 / max(width_px, height_px)
    half_w = width_px * units_per_px / 2.0
    half_h = height_px * units_per_px / 2.0
    return CoordinateSystem(
        units_per_px=units_per_px,
        origin_px=[width_px / 2.0, height_px / 2.0],
        view_bounds=ViewBounds(
            left=-half_w,
            right=half_w,
            bottom=-half_h,
            top=half_h,
        ),
    )
