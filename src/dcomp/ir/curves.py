"""Shared curve geometry helpers usable by both emit and render layers."""

from __future__ import annotations

from dcomp.ir.model import Ring


def cubic_power_basis(
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p1: tuple[float, float],
) -> tuple[float, float, float, float, float, float, float, float]:
    """Convert one cubic Bézier from Bernstein form to the power basis.

    Returns ``(a_x, b_x, c_x, d_x, a_y, b_y, c_y, d_y)`` for
    ``x(t) = a_x t^3 + b_x t^2 + c_x t + d_x`` (and similarly for ``y``).
    Both the emitter and the self-renderer call this function so they agree
    on the curve being drawn.
    """
    x0, y0 = (float(p0[0]), float(p0[1]))
    x1, y1 = (float(c1[0]), float(c1[1]))
    x2, y2 = (float(c2[0]), float(c2[1]))
    x3, y3 = (float(p1[0]), float(p1[1]))
    return (
        -x0 + 3.0 * x1 - 3.0 * x2 + x3,
        3.0 * x0 - 6.0 * x1 + 3.0 * x2,
        -3.0 * x0 + 3.0 * x1,
        x0,
        -y0 + 3.0 * y1 - 3.0 * y2 + y3,
        3.0 * y0 - 6.0 * y1 + 3.0 * y2,
        -3.0 * y0 + 3.0 * y1,
        y0,
    )


def eval_cubic_power(coeffs: tuple[float, float, float, float], t: float) -> float:
    ax, bx, cx, dx = coeffs
    return ((ax * t + bx) * t + cx) * t + dx


def flatten_ir_ring(ring: Ring, *, samples_per_cubic: int = 8) -> list[tuple[float, float]]:
    """Flatten an IR ring to a closed polyline (first point not repeated)."""
    if not ring.vertices:
        return []
    pts: list[tuple[float, float]] = [(float(ring.vertices[0][0]), float(ring.vertices[0][1]))]
    for seg in ring.segments:
        p0 = (float(ring.vertices[seg.v0][0]), float(ring.vertices[seg.v0][1]))
        p1 = (float(ring.vertices[seg.v1][0]), float(ring.vertices[seg.v1][1]))
        if seg.kind == "line" or seg.c1 is None or seg.c2 is None:
            pts.append(p1)
            continue
        c1 = (float(seg.c1[0]), float(seg.c1[1]))
        c2 = (float(seg.c2[0]), float(seg.c2[1]))
        ax, bx, cx, dx, ay, by, cy, dy = cubic_power_basis(p0, c1, c2, p1)
        for k in range(1, samples_per_cubic + 1):
            t = k / samples_per_cubic
            x = ((ax * t + bx) * t + cx) * t + dx
            y = ((ay * t + by) * t + cy) * t + dy
            pts.append((x, y))
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) < 1e-6:
        pts.pop()
    return pts


def fill_points_for_ring(ring: Ring) -> list[tuple[float, float]]:
    """Coarse fill polygon points shared by PL/C emitter and self-renderer."""
    if ring.sampled is not None:
        points = ring.sampled
    else:
        # Custom IR documents may omit the precomputed coarse fill polygon.
        points = flatten_ir_ring(ring, samples_per_cubic=8)
        if len(points) < 3:
            points = ring.vertices
    return [(float(x), float(y)) for x, y in points]
