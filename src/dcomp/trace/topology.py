"""Recover ring topology (outer/hole/parent) by containment testing."""

from __future__ import annotations

from dcomp.trace.base import Coord, TracedRing, flatten_ring


def polygon_signed_area(poly: list[Coord]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def point_in_polygon(point: Coord, poly: list[Coord]) -> bool:
    """Ray-casting point-in-polygon (boundary points are not guaranteed)."""
    x, y = point
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_int:
                inside = not inside
        j = i
    return inside


def _bbox(poly: list[Coord]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def assign_topology(rings: list[TracedRing]) -> None:
    """Set role/parent/area_px on rings in place using containment depth."""
    polys: list[list[Coord]] = []
    areas: list[float] = []
    bboxes: list[tuple[float, float, float, float]] = []

    for ring in rings:
        poly = ring.sampled
        if poly is None or len(poly) < 3:
            poly = flatten_ring(ring, samples_per_cubic=4)
        polys.append(poly)
        area = abs(polygon_signed_area(poly))
        areas.append(area)
        bboxes.append(_bbox(poly) if poly else (0.0, 0.0, 0.0, 0.0))
        ring.area_px = area

    for i, ring in enumerate(rings):
        poly_i = polys[i]
        if len(poly_i) < 3 or areas[i] <= 0:
            ring.role = "outer"
            ring.parent = None
            continue
        point = poly_i[0]
        containers: list[int] = []
        for j in range(len(rings)):
            if i == j or areas[j] <= areas[i] + 1e-9:
                continue
            xmin, ymin, xmax, ymax = bboxes[j]
            in_bbox = (
                xmin - 1e-9 <= point[0] <= xmax + 1e-9 and ymin - 1e-9 <= point[1] <= ymax + 1e-9
            )
            if not in_bbox:
                continue
            if point_in_polygon(point, polys[j]):
                containers.append(j)
        if len(containers) % 2 == 1:
            parent_idx = min(containers, key=lambda j: areas[j])
            ring.role = "hole"
            ring.parent = rings[parent_idx].id
        else:
            ring.role = "outer"
            ring.parent = None
