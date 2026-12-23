"""Tier-P geometry reduction: arc-length resample + Douglas–Peucker."""

from __future__ import annotations

import math

import numpy as np

from dcomp.fit.validate import ring_self_intersects
from dcomp.trace.base import Coord, TracedRing, TracedSegment, flatten_ring
from dcomp.trace.topology import polygon_signed_area


def resample_closed_polyline(points: list[Coord], target_count: int) -> list[Coord]:
    """Resample a closed polyline to exactly target_count points by arc length."""
    n = len(points)
    if n < 3 or target_count < 3:
        return list(points)
    arr = np.asarray(points, dtype=np.float64)
    closed = np.vstack([arr, arr[0]])
    seg = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return list(points)
    targets = np.linspace(0.0, total, target_count, endpoint=False)
    xs = np.interp(targets, cumulative, closed[:, 0])
    ys = np.interp(targets, cumulative, closed[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]


def _point_line_distance(p: Coord, a: Coord, b: Coord) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    denom = math.hypot(dx, dy)
    if denom <= 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    return abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / denom


def douglas_peucker(points: list[Coord], epsilon: float) -> list[Coord]:
    """Open-polyline Douglas–Peucker simplification."""
    n = len(points)
    if n <= 2:
        return list(points)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        max_dist = -1.0
        idx = -1
        for i in range(start + 1, end):
            dist = _point_line_distance(points[i], points[start], points[end])
            if dist > max_dist:
                max_dist = dist
                idx = i
        if max_dist > epsilon and idx != -1:
            keep[idx] = True
            stack.append((start, idx))
            stack.append((idx, end))
    return [p for p, flag in zip(points, keep, strict=True) if flag]


def simplify_closed_polyline(points: list[Coord], epsilon: float) -> list[Coord]:
    """Douglas–Peucker on a closed loop (first point is the fixed anchor)."""
    if len(points) < 3:
        return list(points)
    closed = [*points, points[0]]
    simplified = douglas_peucker(closed, epsilon)
    if len(simplified) > 1 and math.dist(simplified[0], simplified[-1]) < 1e-9:
        simplified.pop()
    return simplified


def simplify_ring(
    ring: TracedRing,
    *,
    epsilon: float,
    vertices_per_region: int,
    samples_per_cubic: int = 12,
) -> tuple[TracedRing | None, str | None]:
    """Flatten/resample/simplify one ring into a pure line ring."""
    pts = flatten_ring(ring, samples_per_cubic=samples_per_cubic)
    if len(pts) < 3 or abs(polygon_signed_area(pts)) <= 1e-9:
        return None, f"ring {ring.id} dropped: degenerate polygon"
    resampled = pts
    if len(pts) > vertices_per_region:
        resampled = resample_closed_polyline(pts, vertices_per_region)
    simplified = simplify_closed_polyline(resampled, epsilon)
    warning: str | None = None
    if len(simplified) < 3:
        simplified = resampled
    if ring_self_intersects(simplified):
        warning = f"ring {ring.id}: simplification self-intersected; kept resampled outline"
        simplified = resampled
    if len(simplified) < 3 or abs(polygon_signed_area(simplified)) <= 1e-9:
        return None, f"ring {ring.id} dropped: degenerate after simplification"
    vertices = [(float(x), float(y)) for x, y in simplified]
    n = len(vertices)
    segments = [TracedSegment("line", i, (i + 1) % n) for i in range(n)]
    out = TracedRing(
        id=ring.id,
        role=ring.role,
        parent=ring.parent,
        closed=True,
        area_px=abs(polygon_signed_area(vertices)),
        vertices=vertices,
        segments=segments,
        sampled=None,
    )
    return out, warning
