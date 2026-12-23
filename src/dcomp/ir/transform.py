"""Pixel <-> graph coordinate transforms.

Graph coordinates are y-up with the origin at the image centre; pixel
coordinates are y-down with the origin at the image top-left.
"""

from __future__ import annotations

from dcomp.ir.model import CoordinateSystem


def px_to_graph(x_px: float, y_px: float, cs: CoordinateSystem) -> tuple[float, float]:
    """Convert one pixel coordinate to graph units."""
    origin_x, origin_y = cs.origin_px
    return ((x_px - origin_x) * cs.units_per_px, (origin_y - y_px) * cs.units_per_px)


def graph_to_px(x: float, y: float, cs: CoordinateSystem) -> tuple[float, float]:
    """Invert :func:`px_to_graph`."""
    origin_x, origin_y = cs.origin_px
    return (x / cs.units_per_px + origin_x, origin_y - y / cs.units_per_px)
