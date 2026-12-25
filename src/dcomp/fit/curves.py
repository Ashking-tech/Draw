"""Cubic fitting and segment-merge helpers for tiers PL/C.

Backend A (Potrace) already returns cubic Bézier segments.  The fit stage's
job for that backend is a segment-*merge* pass: repeatedly collapse adjacent
segments into one cubic when a least-squares cubic stays within ``epsilon`` of
both.  Building a merge tree once per ring makes the result deterministic and
guarantees segment count is monotonically non-increasing as epsilon grows.

For line-only rings (e.g. the contour fallback backend) we fit closed cubics
recursively using the same fixed-endpoint least-squares primitive.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from dcomp.fit.resample import (
    resample_closed_polyline,
    simplify_closed_polyline,
)
from dcomp.fit.validate import ring_self_intersects
from dcomp.trace.base import Coord, TracedRing, TracedSegment, flatten_ring
from dcomp.trace.topology import polygon_signed_area

_SAMPLES_PER_SEGMENT = 8
_FLAT_TOLERANCE = 0.05


@dataclass
class _Node:
    p0: Coord
    c1: Coord
    c2: Coord
    p1: Coord
    kind: str = "cubic"
    error: float = 0.0
    left: _Node | None = None
    right: _Node | None = None


def _dist(a: Coord, b: Coord) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _line_controls(p0: Coord, p1: Coord) -> tuple[Coord, Coord]:
    return (
        (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0),
        (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0),
    )


def _segment_controls(ring: TracedRing, seg: TracedSegment) -> tuple[Coord, Coord, Coord, Coord]:
    p0 = ring.vertices[seg.v0]
    p1 = ring.vertices[seg.v1]
    if seg.kind == "cubic" and seg.c1 is not None and seg.c2 is not None:
        return p0, seg.c1, seg.c2, p1
    c1, c2 = _line_controls(p0, p1)
    return p0, c1, c2, p1


def _sample_segment(p0: Coord, c1: Coord, c2: Coord, p1: Coord, count: int) -> list[Coord]:
    pts: list[Coord] = []
    for i in range(count + 1):
        t = i / count
        mt = 1.0 - t
        b0 = mt * mt * mt
        b1 = 3.0 * mt * mt * t
        b2 = 3.0 * mt * t * t
        b3 = t * t * t
        pts.append(
            (
                b0 * p0[0] + b1 * c1[0] + b2 * c2[0] + b3 * p1[0],
                b0 * p0[1] + b1 * c1[1] + b2 * c2[1] + b3 * p1[1],
            )
        )
    return pts


def _chord_params(points: list[Coord]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cumulative[-1])
    if total <= 1e-12:
        return np.linspace(0.0, 1.0, len(points))
    return cumulative / total


def _eval_power(
    coeffs: tuple[float, float, float, float],
    t: np.ndarray,
) -> np.ndarray:
    a, b, c, d = coeffs
    return ((a * t + b) * t + c) * t + d


def _power_from_controls(
    p0: Coord, c1: Coord, c2: Coord, p1: Coord
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    x = (
        -p0[0] + 3.0 * c1[0] - 3.0 * c2[0] + p1[0],
        3.0 * p0[0] - 6.0 * c1[0] + 3.0 * c2[0],
        -3.0 * p0[0] + 3.0 * c1[0],
        p0[0],
    )
    y = (
        -p0[1] + 3.0 * c1[1] - 3.0 * c2[1] + p1[1],
        3.0 * p0[1] - 6.0 * c1[1] + 3.0 * c2[1],
        -3.0 * p0[1] + 3.0 * c1[1],
        p0[1],
    )
    return x, y


def _fit_cubic_fixed_endpoints(
    points: list[Coord],
) -> tuple[Coord, Coord, np.ndarray, float] | None:
    """Least-squares cubic through ``points`` with fixed first/last points.

    Returns ``(c1, c2, t, max_error)`` or ``None`` if the system is degenerate.
    """
    if len(points) < 2:
        return None
    p0 = points[0]
    p3 = points[-1]
    if _dist(p0, p3) <= 1e-9 and len(points) < 3:
        return None
    arr = np.asarray(points, dtype=np.float64)
    t = _chord_params(points)
    mt = 1.0 - t
    b0 = mt**3
    b1 = 3.0 * mt * mt * t
    b2 = 3.0 * mt * t * t
    b3 = t**3
    rhs_x = arr[:, 0] - b0 * p0[0] - b3 * p3[0]
    rhs_y = arr[:, 1] - b0 * p0[1] - b3 * p3[1]
    # Solve x/y coordinates independently with shared normal matrix.
    a = np.zeros((len(points), 2), dtype=np.float64)
    a[:, 0] = b1
    a[:, 1] = b2
    try:
        sol_x, _, rank_x, _ = np.linalg.lstsq(a, rhs_x, rcond=None)
        sol_y, _, rank_y, _ = np.linalg.lstsq(a, rhs_y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank_x < 2 or rank_y < 2:
        return None
    c1 = (float(sol_x[0]), float(sol_y[0]))
    c2 = (float(sol_x[1]), float(sol_y[1]))
    if not all(math.isfinite(v) for v in (*c1, *c2)):
        return None
    # A wild control-point loop is not a useful cubic even if sample error is low.
    chord = max(_dist(p0, p3), 1e-6)
    if _dist(c1, p0) + _dist(c1, c2) + _dist(c2, p3) > chord * 20.0:
        return None
    xcoef, ycoef = _power_from_controls(p0, c1, c2, p3)
    ex = _eval_power(xcoef, t) - arr[:, 0]
    ey = _eval_power(ycoef, t) - arr[:, 1]
    max_error = float(np.max(np.hypot(ex, ey)))
    return c1, c2, t, max_error


def _is_flat(p0: Coord, c1: Coord, c2: Coord, p1: Coord) -> bool:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return False
    cross1 = abs(dx * (c1[1] - p0[1]) - dy * (c1[0] - p0[0])) / length
    cross2 = abs(dx * (c2[1] - p0[1]) - dy * (c2[0] - p0[0])) / length
    return max(cross1, cross2) <= _FLAT_TOLERANCE


def _merge_nodes(left: _Node, right: _Node) -> _Node | None:
    samples = _sample_segment(left.p0, left.c1, left.c2, left.p1, _SAMPLES_PER_SEGMENT)
    right_samples = _sample_segment(right.p0, right.c1, right.c2, right.p1, _SAMPLES_PER_SEGMENT)
    samples.extend(right_samples[1:])
    fitted = _fit_cubic_fixed_endpoints(samples)
    if fitted is None:
        return None
    c1, c2, _, max_error = fitted
    kind = (
        "line"
        if left.kind == "line" and right.kind == "line" and _is_flat(left.p0, c1, c2, right.p1)
        else "cubic"
    )
    return _Node(
        p0=left.p0,
        c1=c1,
        c2=c2,
        p1=right.p1,
        kind=kind,
        error=max(max_error, left.error, right.error),
        left=left,
        right=right,
    )


def _merge_for_epsilon(nodes: list[_Node], epsilon: float) -> list[_Node]:
    """Heap-based adjacent merge stop at ``epsilon`` (O(n log n) fits)."""
    n = len(nodes)
    if n <= 3:
        return list(nodes)
    active: dict[int, _Node] = dict(enumerate(nodes))
    prev = {i: (i - 1) % n for i in range(n)}
    nxt = {i: (i + 1) % n for i in range(n)}
    heap: list[tuple[float, int, int, int, _Node]] = []
    serial = 0
    counter = n

    def push(i: int, j: int) -> None:
        nonlocal serial
        merged = _merge_nodes(active[i], active[j])
        if merged is not None:
            heapq.heappush(heap, (merged.error, serial, i, j, merged))
            serial += 1

    for i in range(n):
        push(i, nxt[i])

    while len(active) > 3 and heap:
        err, _, i, j, merged = heapq.heappop(heap)
        if i not in active or j not in active or nxt.get(i) != j:
            continue
        if err > epsilon:
            break
        p = prev[i]
        nx = nxt[j]
        new_id = counter
        counter += 1
        active[new_id] = merged
        del active[i], active[j]
        del prev[i], prev[j], nxt[i], nxt[j]
        nxt[p] = new_id
        prev[new_id] = p
        nxt[new_id] = nx
        prev[nx] = new_id
        push(p, new_id)
        push(new_id, nx)

    start = min(active)
    order: list[int] = []
    cur = start
    for _ in range(len(active)):
        order.append(cur)
        cur = nxt[cur]
    return [active[idx] for idx in order]


def _build_merge_tree(nodes: list[_Node]) -> list[_Node]:
    """Merge adjacent pairs by increasing fit error until only three remain."""
    current = list(nodes)
    while len(current) > 3:
        best_error = math.inf
        best_pair: tuple[int, int, _Node] | None = None
        m = len(current)
        for i in range(m):
            j = (i + 1) % m
            merged = _merge_nodes(current[i], current[j])
            if merged is None:
                continue
            if merged.error < best_error:
                best_error = merged.error
                best_pair = (i, j, merged)
        if best_pair is None:
            break
        i, j, merged = best_pair
        if j == 0:
            # Wrap pair (last, first): traversal starts at the last node.
            current = [merged, *current[1:-1]]
        else:
            current = [*current[:i], merged, *current[i + 2 :]]
    return current


def _collect_nodes(nodes: list[_Node], epsilon: float) -> list[_Node]:
    output: list[_Node] = []

    def walk(node: _Node) -> None:
        if node.left is not None and node.right is not None and node.error <= epsilon:
            output.append(node)
            return
        if node.left is not None and node.right is not None:
            walk(node.left)
            walk(node.right)
            return
        output.append(node)

    for node in nodes:
        walk(node)
    return output


def _split_node_at_half(node: _Node) -> tuple[_Node, _Node]:
    p0, c1, c2, p1 = node.p0, node.c1, node.c2, node.p1
    m01 = ((p0[0] + c1[0]) / 2, (p0[1] + c1[1]) / 2)
    m12 = ((c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2)
    m23 = ((c2[0] + p1[0]) / 2, (c2[1] + p1[1]) / 2)
    m012 = ((m01[0] + m12[0]) / 2, (m01[1] + m12[1]) / 2)
    m123 = ((m12[0] + m23[0]) / 2, (m12[1] + m23[1]) / 2)
    mid = ((m012[0] + m123[0]) / 2, (m012[1] + m123[1]) / 2)
    left = _Node(p0=p0, c1=m01, c2=m012, p1=mid, kind=node.kind, error=node.error)
    right = _Node(p0=mid, c1=m123, c2=m23, p1=p1, kind=node.kind, error=node.error)
    return left, right


def _segments_to_nodes(ring: TracedRing) -> list[_Node]:
    nodes: list[_Node] = []
    for seg in ring.segments:
        p0, c1, c2, p1 = _segment_controls(ring, seg)
        kind = "cubic" if seg.kind == "cubic" else "line"
        if kind == "cubic" and _is_flat(p0, c1, c2, p1):
            kind = "line"
        nodes.append(_Node(p0=p0, c1=c1, c2=c2, p1=p1, kind=kind))
    return nodes


def _fit_open_points(points: list[Coord], epsilon: float, depth: int = 0) -> list[_Node]:
    # Remove consecutive duplicates.
    clean = [points[0]]
    for point in points[1:]:
        if _dist(point, clean[-1]) > 1e-9:
            clean.append(point)
    if len(clean) < 2:
        return []
    p0, p1 = clean[0], clean[-1]
    if len(clean) == 2:
        c1, c2 = _line_controls(p0, p1)
        return [_Node(p0=p0, c1=c1, c2=c2, p1=p1, kind="line")]
    fitted = _fit_cubic_fixed_endpoints(clean)
    if fitted is not None:
        c1, c2, _, max_error = fitted
        if max_error <= epsilon or depth >= 14:
            kind = "line" if _is_flat(p0, c1, c2, p1) else "cubic"
            return [_Node(p0=p0, c1=c1, c2=c2, p1=p1, kind=kind, error=max_error)]
    # Split at the worst point (or the middle if the fit was degenerate).
    if fitted is not None:
        c1, c2, t, _ = fitted
        xcoef, ycoef = _power_from_controls(p0, c1, c2, p1)
        arr = np.asarray(clean, dtype=np.float64)
        ex = _eval_power(xcoef, t) - arr[:, 0]
        ey = _eval_power(ycoef, t) - arr[:, 1]
        worst = int(np.argmax(np.hypot(ex, ey)))
    else:
        worst = len(clean) // 2
    if worst <= 0 or worst >= len(clean) - 1:
        worst = len(clean) // 2
    left = _fit_open_points(clean[: worst + 1], epsilon, depth + 1)
    right = _fit_open_points(clean[worst:], epsilon, depth + 1)
    return [*left, *right]


def _fit_closed_polyline(points: list[Coord], epsilon: float) -> list[_Node]:
    clean: list[Coord] = []
    for point in points:
        if not clean or _dist(point, clean[-1]) > 1e-9:
            clean.append(point)
    if len(clean) > 1 and _dist(clean[0], clean[-1]) <= 1e-9:
        clean.pop()
    if len(clean) < 3:
        return []
    # Split the closed loop at two well-separated anchor points.
    anchor = max(range(1, len(clean)), key=lambda i: _dist(clean[0], clean[i]))
    first = clean[: anchor + 1]
    second = [*clean[anchor:], clean[0]]
    nodes = [*_fit_open_points(first, epsilon), *_fit_open_points(second, epsilon)]
    # The IR ring model requires at least three vertices/segments.
    guard = 0
    while 0 < len(nodes) < 3 and guard < 4:
        longest = max(
            range(len(nodes)),
            key=lambda i: _dist(nodes[i].p0, nodes[i].p1),
        )
        left, right = _split_node_at_half(nodes[longest])
        nodes = [*nodes[:longest], left, right, *nodes[longest + 1 :]]
        guard += 1
    return nodes


def _nodes_to_ring(ring: TracedRing, nodes: list[_Node]) -> TracedRing:
    if len(nodes) < 3:
        raise ValueError(f"ring {ring.id}: cubic fit produced fewer than 3 segments")
    vertices: list[Coord] = []
    segments: list[TracedSegment] = []
    for node in nodes:
        p0 = (float(node.p0[0]), float(node.p0[1]))
        vertices.append(p0)
        if node.kind == "line":
            segments.append(TracedSegment("line", len(segments), (len(segments) + 1) % len(nodes)))
        else:
            c1 = (float(node.c1[0]), float(node.c1[1]))
            c2 = (float(node.c2[0]), float(node.c2[1]))
            segments.append(
                TracedSegment(
                    "cubic",
                    len(segments),
                    (len(segments) + 1) % len(nodes),
                    c1,
                    c2,
                )
            )
    # Ensure the chain closes exactly at every shared vertex.
    # (Due to tree order, node p1 equals next node p0 within float tolerance.)
    n = len(vertices)
    fixed_segments: list[TracedSegment] = []
    for i, seg in enumerate(segments):
        fixed_segments.append(TracedSegment(seg.kind, i, (i + 1) % n, seg.c1, seg.c2))
    return TracedRing(
        id=ring.id,
        role=ring.role,
        parent=ring.parent,
        closed=True,
        area_px=abs(polygon_signed_area(vertices)),
        vertices=vertices,
        segments=fixed_segments,
        sampled=None,
    )


def _fill_polygon(ring: TracedRing, epsilon: float, vertices_per_region: int) -> list[Coord]:
    flat = flatten_ring(ring, samples_per_cubic=12)
    if len(flat) < 3:
        flat = list(ring.vertices)
    # Coarse fill: simplify gently, then enforce the vertex cap.
    simplified = simplify_closed_polyline(flat, max(0.25, epsilon * 0.5))
    if len(simplified) < 3:
        simplified = flat
    if len(simplified) > vertices_per_region:
        simplified = resample_closed_polyline(simplified, vertices_per_region)
    if len(simplified) < 3:
        simplified = resample_closed_polyline(flat, min(vertices_per_region, max(3, len(flat))))
    return [(float(x), float(y)) for x, y in simplified]


def _refine_simple(
    ring: TracedRing, selected: list[_Node], epsilon: float
) -> tuple[TracedRing | None, int]:
    """Split merged nodes until the flattened outline is simple (or leaves)."""
    nodes = list(selected)
    splits = 0
    for _ in range(64):
        candidate = _nodes_to_ring(ring, nodes)
        flat = flatten_ring(candidate, samples_per_cubic=8)
        if not ring_self_intersects(flat):
            return candidate, splits
        splittable = [
            (idx, node)
            for idx, node in enumerate(nodes)
            if node.left is not None and node.right is not None
        ]
        if not splittable:
            return None, splits
        # Revert the highest-error merge first; this keeps the fit as close
        # as possible to the requested epsilon while removing the crossing.
        idx, node = max(splittable, key=lambda item: (item[1].error, -item[0]))
        left = node.left
        right = node.right
        assert left is not None and right is not None
        nodes = [*nodes[:idx], left, right, *nodes[idx + 1 :]]
        splits += 1
    return None, splits


def fit_ring_cubics(
    ring: TracedRing,
    *,
    epsilon: float,
    vertices_per_region: int,
) -> tuple[TracedRing | None, str | None]:
    """Fit/merge one traced ring into cubic and line segments.

    Returns ``(ring, warning)``; ``ring`` is ``None`` if the outline is
    degenerate and should be dropped.
    """
    if len(ring.vertices) < 3 or len(ring.segments) < 3:
        return None, f"ring {ring.id} dropped: degenerate outline"
    has_cubic = any(seg.kind == "cubic" for seg in ring.segments)
    warning: str | None = None
    try:
        if has_cubic:
            nodes = _segments_to_nodes(ring)
            selected = _merge_for_epsilon(nodes, epsilon)
            fitted, splits = _refine_simple(ring, selected, epsilon)
            if fitted is None:
                # Leaves themselves intersect (rare); revert to input outline.
                fitted = _nodes_to_ring(ring, nodes)
                splits = -1
            if splits > 0:
                warning = (
                    f"ring {ring.id}: segment merge self-intersected; reverted {splits} merge(s)"
                )
            elif splits < 0:
                warning = f"ring {ring.id}: cubic fit self-intersected; kept original outline"
        else:
            points = flatten_ring(ring, samples_per_cubic=4)
            if len(points) < 3 or abs(polygon_signed_area(points)) <= 1e-9:
                return None, f"ring {ring.id} dropped: degenerate polygon"
            nodes = _fit_closed_polyline(points, epsilon)
            fitted = _nodes_to_ring(ring, nodes)
    except (ValueError, IndexError) as exc:
        return None, f"ring {ring.id} dropped: cubic fit failed ({exc})"

    fill = _fill_polygon(fitted, epsilon, vertices_per_region)
    if len(fill) < 3 or abs(polygon_signed_area(fill)) <= 1e-9:
        return None, f"ring {ring.id} dropped: degenerate after cubic fit"

    # Final guard (covers line-only fits too): revert to input outline if the
    # fitted curve crosses itself but the traced input did not.
    flat_fitted = flatten_ring(fitted, samples_per_cubic=8)
    if ring_self_intersects(flat_fitted):
        flat_original = flatten_ring(ring, samples_per_cubic=8)
        if not ring_self_intersects(flat_original):
            warning = f"ring {ring.id}: cubic fit self-intersected; kept original outline"
            filled_orig = _fill_polygon(ring, epsilon, vertices_per_region)
            ring.sampled = filled_orig
            ring.area_px = abs(polygon_signed_area(filled_orig))
            return ring, warning
        return None, f"ring {ring.id} dropped: self-intersecting outline"

    fitted.sampled = fill
    fitted.area_px = abs(polygon_signed_area(fill))
    return fitted, warning


def offset_closed_polygon(points: list[Coord], distance: float) -> list[Coord]:
    """Miter-offset a closed polygon outward by ``distance`` pixels.

    Used for the seam-bleed pass.  Callers validate the result for
    self-intersection and fall back to the unbled polygon if needed.
    """
    if distance <= 0 or len(points) < 3:
        return list(points)
    n = len(points)
    area = polygon_signed_area(points)
    sign = 1.0 if area >= 0 else -1.0
    normals: list[Coord] = []
    for i in range(n):
        p0 = points[i]
        p1 = points[(i + 1) % n]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            normals.append((0.0, 0.0))
        else:
            normals.append((sign * dy / length, -sign * dx / length))
    out: list[Coord] = []
    for i in range(n):
        n_prev = normals[(i - 1) % n]
        n_next = normals[i]
        bx = n_prev[0] + n_next[0]
        by = n_prev[1] + n_next[1]
        blen = math.hypot(bx, by)
        if blen <= 1e-9:
            mx, my = n_next if math.hypot(*n_next) > 0 else (0.0, 0.0)
        else:
            bx /= blen
            by /= blen
            dot = bx * n_prev[0] + by * n_prev[1]
            scale = 1.0 / max(dot, 0.35)
            if math.hypot(bx * scale, by * scale) > 3.0:
                scale = 3.0 / max(math.hypot(bx, by), 1e-9)
            mx, my = bx * scale, by * scale
        out.append((float(points[i][0] + mx * distance), float(points[i][1] + my * distance)))
    return out
