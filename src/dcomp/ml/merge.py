"""Patch-stroke seam merging, duplicate removal and fragment joining."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PatchStroke:
    """One predicted cubic in full-image pixel coordinates."""

    points: np.ndarray  # (4, 2) global pixel coords
    existence: float
    origin: tuple[int, int]  # source patch origin (x, y)


@dataclass(frozen=True)
class _WorkingStroke:
    """Internal stroke plus cached sampled polyline and endpoint tangents."""

    points: np.ndarray
    sampled: np.ndarray
    start_dir: np.ndarray
    end_dir: np.ndarray
    length: float
    existence: float
    origin: tuple[int, int]


def sample_cubic_pixels(points: np.ndarray, *, samples: int = 12) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    t = np.linspace(0.0, 1.0, max(2, int(samples)), dtype=np.float64)[:, None]
    u = 1.0 - t
    return (u**3) * p[0] + 3 * (u**2) * t * p[1] + 3 * u * (t**2) * p[2] + (t**3) * p[3]


def _polyline_length(polyline: np.ndarray) -> float:
    if len(polyline) < 2:
        return 0.0
    diffs = np.diff(polyline, axis=0)
    return float(np.sqrt((diffs**2).sum(axis=1)).sum())


def _directed_mean_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None, :] - b[None, :, :]
    dist2 = (diff**2).sum(axis=2)
    return float(np.sqrt(dist2.min(axis=1)).mean())


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return np.zeros(2, dtype=np.float64)
    return vector / norm


def _endpoint_tangents(sampled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(sampled) < 2:
        zero = np.zeros(2, dtype=np.float64)
        return zero, zero
    span = max(1, len(sampled) // 4)
    start_dir = _unit(sampled[span] - sampled[0])
    end_dir = _unit(sampled[-1] - sampled[-1 - span])
    return start_dir, end_dir


def _make_working(
    points: np.ndarray,
    *,
    existence: float,
    origin: tuple[int, int],
    samples: int,
) -> _WorkingStroke:
    sampled = sample_cubic_pixels(points, samples=samples)
    start_dir, end_dir = _endpoint_tangents(sampled)
    return _WorkingStroke(
        points=points,
        sampled=sampled,
        start_dir=start_dir,
        end_dir=end_dir,
        length=_polyline_length(sampled),
        existence=float(existence),
        origin=origin,
    )


def fit_cubic_to_polyline(polyline: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares cubic Bézier through ordered points with fixed endpoints.

    Returns ``(control_points, max_residual_px)``. Chord-length parameterization
    keeps the fit stable for unevenly sampled fragments and joined seams.
    """
    pts = np.asarray(polyline, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("polyline must have shape (N, 2) with N >= 2")
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.sqrt((diffs**2).sum(axis=1))
    totals = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    total = float(totals[-1])
    if total < 1e-9:
        raise ValueError("polyline must have non-zero length")
    t = totals / total
    u = 1.0 - t
    b0 = u**3
    b1 = 3.0 * (u**2) * t
    b2 = 3.0 * u * (t**2)
    b3 = t**3
    p0 = pts[0]
    p3 = pts[-1]
    basis = np.column_stack([b1, b2])
    rhs = pts - b0[:, None] * p0 - b3[:, None] * p3
    solution, *_ = np.linalg.lstsq(basis, rhs, rcond=None)
    controls = np.vstack([p0, solution[0], solution[1], p3]).astype(np.float64)
    fitted = (
        b0[:, None] * p0 + b1[:, None] * solution[0] + b2[:, None] * solution[1] + b3[:, None] * p3
    )
    residuals = np.linalg.norm(fitted - pts, axis=1)
    return controls, float(residuals.max(initial=0.0))


def _try_join_orientation(
    a: _WorkingStroke,
    b: _WorkingStroke,
    *,
    reverse_a: bool,
    reverse_b: bool,
    max_distance: float,
    max_distance_sq: float,
    max_angle_cos: float,
    max_fit_error_px: float,
    samples: int,
) -> tuple[float, _WorkingStroke] | None:
    a_end = a.sampled[0] if reverse_a else a.sampled[-1]
    b_start = b.sampled[-1] if reverse_b else b.sampled[0]
    dx = float(a_end[0] - b_start[0])
    dy = float(a_end[1] - b_start[1])
    gap_sq = dx * dx + dy * dy
    if gap_sq > max_distance_sq:
        return None
    a_dir = -a.start_dir if reverse_a else a.end_dir
    b_dir = -b.end_dir if reverse_b else b.start_dir
    dot = float(a_dir[0] * b_dir[0] + a_dir[1] * b_dir[1])
    if dot < max_angle_cos:
        return None
    angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    gap = math.sqrt(gap_sq)
    a_sampled = a.sampled[::-1] if reverse_a else a.sampled
    b_sampled = b.sampled[::-1] if reverse_b else b.sampled
    combined = np.vstack([a_sampled, b_sampled[1:]])
    try:
        controls, fit_error = fit_cubic_to_polyline(combined)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if fit_error > max_fit_error_px:
        return None
    # Reject wild fits whose control points run far outside the fragments.
    combined_span = float(np.ptp(combined, axis=0).max())
    controls_span = float(np.ptp(controls, axis=0).max())
    if controls_span > max(24.0, combined_span * 2.5):
        return None
    # Weighted confidence keeps long source fragments influential.
    existence = (a.existence * a.length + b.existence * b.length) / max(a.length + b.length, 1e-9)
    origin = a.origin if a.existence >= b.existence else b.origin
    joined = _make_working(
        controls,
        existence=existence,
        origin=origin,
        samples=samples,
    )
    score = gap + 0.05 * angle + 0.5 * fit_error
    return score, joined


def _build_endpoint_grid(
    strokes: list[_WorkingStroke], cell_size: float
) -> dict[tuple[int, int], list[int]]:
    grid: dict[tuple[int, int], list[int]] = {}
    for index, stroke in enumerate(strokes):
        for point in (stroke.sampled[0], stroke.sampled[-1]):
            key = (
                math.floor(float(point[0]) / cell_size),
                math.floor(float(point[1]) / cell_size),
            )
            grid.setdefault(key, []).append(index)
    return grid


def _nearby_indices(
    stroke: _WorkingStroke,
    grid: dict[tuple[int, int], list[int]],
    cell_size: float,
) -> list[int]:
    seen: set[int] = set()
    nearby: list[int] = []
    for point in (stroke.sampled[0], stroke.sampled[-1]):
        cx = math.floor(float(point[0]) / cell_size)
        cy = math.floor(float(point[1]) / cell_size)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for index in grid.get((cx + ox, cy + oy), ()):
                    if index not in seen:
                        seen.add(index)
                        nearby.append(index)
    return nearby


def _best_join(
    anchor: _WorkingStroke,
    others: list[_WorkingStroke],
    *,
    used: list[bool],
    grid: dict[tuple[int, int], list[int]],
    cell_size: float,
    max_distance: float,
    max_distance_sq: float,
    max_angle_cos: float,
    max_fit_error_px: float,
    samples: int,
) -> tuple[int, _WorkingStroke] | None:
    best: tuple[float, int, _WorkingStroke] | None = None
    for index in _nearby_indices(anchor, grid, cell_size):
        if used[index]:
            continue
        other = others[index]
        for reverse_a in (False, True):
            for reverse_b in (False, True):
                result = _try_join_orientation(
                    anchor,
                    other,
                    reverse_a=reverse_a,
                    reverse_b=reverse_b,
                    max_distance=max_distance,
                    max_distance_sq=max_distance_sq,
                    max_angle_cos=max_angle_cos,
                    max_fit_error_px=max_fit_error_px,
                    samples=samples,
                )
                if result is None:
                    continue
                score, joined = result
                if best is None or score < best[0]:
                    best = (score, index, joined)
    if best is None:
        return None
    return best[1], best[2]


def _join_working_strokes(
    strokes: list[_WorkingStroke],
    *,
    max_distance: float,
    max_angle_deg: float,
    max_fit_error_px: float,
    samples: int,
) -> list[_WorkingStroke]:
    if max_distance <= 0 or max_angle_deg <= 0 or not strokes:
        return list(strokes)
    cell_size = max(float(max_distance), 1e-6)
    grid = _build_endpoint_grid(strokes, cell_size)
    max_distance_sq = float(max_distance) ** 2
    max_angle_cos = math.cos(math.radians(float(max_angle_deg)))
    order = sorted(
        range(len(strokes)),
        key=lambda index: strokes[index].length * max(strokes[index].existence, 0.05),
        reverse=True,
    )
    used = [False] * len(strokes)
    result: list[_WorkingStroke] = []
    for start_index in order:
        if used[start_index]:
            continue
        used[start_index] = True
        chain = strokes[start_index]
        while True:
            joined = _best_join(
                chain,
                strokes,
                used=used,
                grid=grid,
                cell_size=cell_size,
                max_distance=max_distance,
                max_distance_sq=max_distance_sq,
                max_angle_cos=max_angle_cos,
                max_fit_error_px=max_fit_error_px,
                samples=samples,
            )
            if joined is None:
                break
            partner_index, chain = joined
            used[partner_index] = True
        result.append(chain)
    return result


def merge_patch_strokes(
    candidates: list[PatchStroke],
    *,
    dedupe_tolerance_px: float = 2.5,
    max_strokes: int | None = None,
    samples: int = 12,
    min_length_px: float = 1.5,
    join_gap_px: float = 14.0,
    join_max_angle_deg: float = 25.0,
    join_max_fit_error_px: float = 3.0,
) -> list[PatchStroke]:
    """Merge duplicate and fragmented predictions from overlapping patches.

    Pipeline:
    1. sample each cubic and drop degenerate short marks;
    2. dedupe overlapping-patch predictions by bidirectional mean distance;
    3. greedily join fragments whose endpoints are close and tangents aligned,
       refitting each joined chain to one cubic with bounded residual;
    4. cap to ``max_strokes`` by length-weighted existence so tiny noise marks
       are dropped before useful long strokes.
    """
    if dedupe_tolerance_px < 0:
        raise ValueError("dedupe_tolerance_px must be >= 0")
    if max_strokes is not None and max_strokes < 0:
        raise ValueError("max_strokes must be >= 0")
    if join_gap_px < 0:
        raise ValueError("join_gap_px must be >= 0")
    if not 0 < join_max_angle_deg <= 180:
        raise ValueError("join_max_angle_deg must be in (0, 180]")
    if join_max_fit_error_px < 0:
        raise ValueError("join_max_fit_error_px must be >= 0")
    prepared: list[tuple[PatchStroke, np.ndarray, np.ndarray]] = []
    for candidate in candidates:
        pts = np.asarray(candidate.points, dtype=np.float64)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            continue
        sampled = sample_cubic_pixels(pts, samples=samples)
        if _polyline_length(sampled) < min_length_px:
            continue
        bbox = np.array(
            [sampled[:, 0].min(), sampled[:, 1].min(), sampled[:, 0].max(), sampled[:, 1].max()]
        )
        prepared.append((candidate, sampled, bbox))
    prepared.sort(key=lambda item: -float(item[0].existence))

    kept: list[tuple[PatchStroke, np.ndarray, np.ndarray]] = []
    tol = float(dedupe_tolerance_px)
    for candidate, sampled, bbox in prepared:
        duplicate = False
        for _, kept_sampled, kept_bbox in kept:
            if (
                bbox[0] > kept_bbox[2] + tol
                or kept_bbox[0] > bbox[2] + tol
                or bbox[1] > kept_bbox[3] + tol
                or kept_bbox[1] > bbox[3] + tol
            ):
                continue
            d_ab = _directed_mean_distance(sampled, kept_sampled)
            if d_ab > tol:
                continue
            d_ba = _directed_mean_distance(kept_sampled, sampled)
            if max(d_ab, d_ba) <= tol:
                duplicate = True
                break
        if not duplicate:
            kept.append((candidate, sampled, bbox))

    working = [
        _make_working(
            np.asarray(candidate.points, dtype=np.float64),
            existence=candidate.existence,
            origin=candidate.origin,
            samples=samples,
        )
        for candidate, _, _ in kept
    ]
    joined = _join_working_strokes(
        working,
        max_distance=float(join_gap_px),
        max_angle_deg=float(join_max_angle_deg),
        max_fit_error_px=float(join_max_fit_error_px),
        samples=samples,
    )
    joined.sort(
        key=lambda stroke: (
            -stroke.length * max(stroke.existence, 0.05),
            -stroke.length,
        )
    )
    if max_strokes is not None:
        joined = joined[: int(max_strokes)]
    return [
        PatchStroke(points=stroke.points, existence=stroke.existence, origin=stroke.origin)
        for stroke in joined
    ]


__all__ = [
    "PatchStroke",
    "fit_cubic_to_polyline",
    "merge_patch_strokes",
    "sample_cubic_pixels",
]
