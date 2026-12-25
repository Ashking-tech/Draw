"""Classical line-art baseline: threshold -> skeleton -> trace -> fit cubics.

This is both the Phase 4 comparison baseline and a practical way to create
cubic-Bézier training labels from allowed real line art.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from dcomp.fit.cubic import fit_cubic_to_polyline, sample_cubic_curve
from dcomp.ir.strokes import StrokeDocument
from dcomp.trace.xdog import extract_xdog_line_map


@dataclass(frozen=True)
class ClassicalBaselineConfig:
    """Parameters for the classical threshold/skeleton/cubic-fit baseline."""

    line_threshold: float = 0.35
    tolerance_px: float = 1.5
    min_component_px: int = 12
    min_stroke_length_px: float = 4.0
    smooth_sigma_px: float = 1.0
    resample_step_px: float = 1.5
    max_depth: int = 10
    max_strokes: int | None = 200

    def __post_init__(self) -> None:
        if not 0.0 <= self.line_threshold <= 1.0:
            raise ValueError("line_threshold must be in [0, 1]")
        if self.tolerance_px <= 0.0:
            raise ValueError("tolerance_px must be > 0")
        if self.min_component_px < 0:
            raise ValueError("min_component_px must be >= 0")
        if self.min_stroke_length_px <= 0.0:
            raise ValueError("min_stroke_length_px must be > 0")
        if self.smooth_sigma_px < 0.0:
            raise ValueError("smooth_sigma_px must be >= 0")
        if self.resample_step_px <= 0.0:
            raise ValueError("resample_step_px must be > 0")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if self.max_strokes is not None and self.max_strokes < 1:
            raise ValueError("max_strokes must be >= 1 or None")


def _polyline_length(polyline: np.ndarray) -> float:
    if len(polyline) < 2:
        return 0.0
    diffs = np.diff(polyline, axis=0)
    return float(np.sqrt((diffs**2).sum(axis=1)).sum())


def _remove_small_components(mask: np.ndarray, min_component_px: int) -> np.ndarray:
    if min_component_px <= 1 or not mask.any():
        return mask.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return mask.copy()
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_component_px:
            keep[label] = True
    return keep[labels]


def _skeleton_neighbors(
    skeleton: np.ndarray,
) -> tuple[
    list[tuple[int, int]],
    set[tuple[int, int]],
    dict[tuple[int, int], list[tuple[int, int]]],
]:
    ys, xs = np.nonzero(skeleton)
    pixels = [(int(y), int(x)) for y, x in zip(ys, xs, strict=True)]
    pixel_set = set(pixels)
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y, x in pixels:
        linked: list[tuple[int, int]] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                other = (y + dy, x + dx)
                if other not in pixel_set:
                    continue
                # Avoid triangle shortcuts at staircase corners: connect
                # diagonally only when no shared orthogonal pixel bridges it.
                if dx != 0 and dy != 0:
                    if (y, x + dx) in pixel_set or (y + dy, x) in pixel_set:
                        continue
                linked.append(other)
        neighbors[(y, x)] = linked
    return pixels, pixel_set, neighbors


def _trace_skeleton(skeleton: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Trace skeleton pixels into ordered open/closed polylines (x, y)."""
    pixels, pixel_set, neighbors = _skeleton_neighbors(skeleton)
    if not pixels:
        return []
    degrees = {pixel: len(neighbors[pixel]) for pixel in pixels}
    node_pixels = {pixel for pixel in pixels if degrees[pixel] != 2}

    clusters: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    cluster_of: dict[tuple[int, int], int] = {}
    visited_nodes: set[tuple[int, int]] = set()
    for start in sorted(node_pixels):
        if start in visited_nodes:
            continue
        stack = [start]
        visited_nodes.add(start)
        component: list[tuple[int, int]] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for other in neighbors[current]:
                if other in node_pixels and other not in visited_nodes:
                    visited_nodes.add(other)
                    stack.append(other)
        center = np.mean([[float(x), float(y)] for y, x in component], axis=0)
        cluster_id = len(clusters)
        clusters.append((center, component))
        for pixel in component:
            cluster_of[pixel] = cluster_id

    traced: list[tuple[np.ndarray, bool]] = []
    visited: set[tuple[int, int]] = set()
    for cluster_id, (center, component) in enumerate(clusters):
        for start in sorted(component):
            for first in neighbors[start]:
                if first in node_pixels or first in visited:
                    continue
                chain = [first]
                visited.add(first)
                previous = start
                current = first
                end_cluster: int | None = None
                while True:
                    candidates = [q for q in neighbors[current] if q != previous]
                    if not candidates:
                        break
                    nxt = candidates[0]
                    if nxt in node_pixels:
                        end_cluster = cluster_of[nxt]
                        break
                    if nxt in visited:
                        break
                    chain.append(nxt)
                    visited.add(nxt)
                    previous, current = current, nxt
                points = [center] + [
                    np.array([float(x), float(y)], dtype=np.float64) for y, x in chain
                ]
                closed = False
                if end_cluster is not None:
                    end_center = clusters[end_cluster][0]
                    points.append(end_center)
                    closed = end_cluster == cluster_id and len(points) >= 4
                if len(points) >= 2:
                    arr = np.vstack(points)
                    if not closed and np.linalg.norm(arr[0] - arr[-1]) <= 1e-6 and len(arr) >= 4:
                        closed = True
                    traced.append((arr, closed))

    # Connected components with no endpoints/junctions are pure cycles.
    for start in sorted(pixels):
        if start in node_pixels or start in visited:
            continue
        chain = [start]
        visited.add(start)
        previous: tuple[int, int] | None = None
        current = start
        closed = False
        while True:
            candidates = [q for q in neighbors[current] if q != previous]
            if not candidates:
                break
            nxt = candidates[0]
            if nxt == start:
                closed = True
                break
            if nxt in visited:
                break
            chain.append(nxt)
            visited.add(nxt)
            previous, current = current, nxt
        if len(chain) < 2:
            continue
        arr = np.array([[float(x), float(y)] for y, x in chain], dtype=np.float64)
        if closed and len(arr) >= 3:
            arr = np.vstack([arr, arr[0:1]])
            traced.append((arr, True))
        else:
            traced.append((arr, False))
    return traced


def _dedupe_consecutive(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pts
    keep = [0]
    for index in range(1, len(pts)):
        if np.linalg.norm(pts[index] - pts[keep[-1]]) > 1e-9:
            keep.append(index)
    return pts[keep]


def _prepare_polyline(
    points: np.ndarray,
    *,
    closed: bool,
    config: ClassicalBaselineConfig,
) -> np.ndarray | None:
    pts = _dedupe_consecutive(points)
    if closed:
        if len(pts) >= 2 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-6:
            pts = pts[:-1]
        if len(pts) < 3:
            return None
        if config.smooth_sigma_px > 0.0 and len(pts) >= 4:
            x = gaussian_filter1d(pts[:, 0], config.smooth_sigma_px, mode="wrap")
            y = gaussian_filter1d(pts[:, 1], config.smooth_sigma_px, mode="wrap")
            pts = np.column_stack([x, y])
        ring = np.vstack([pts, pts[0:1]])
        diffs = np.diff(ring, axis=0)
        segment_lengths = np.sqrt((diffs**2).sum(axis=1))
        cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
        total = float(cumulative[-1])
        if total < config.min_stroke_length_px:
            return None
        count = max(4, int(round(total / config.resample_step_px)))
        targets = np.linspace(0.0, total, count, endpoint=False)
        x = np.interp(targets, cumulative, ring[:, 0])
        y = np.interp(targets, cumulative, ring[:, 1])
        sampled = np.column_stack([x, y])
        return np.vstack([sampled, sampled[0:1]])

    if len(pts) < 2:
        return None
    if config.smooth_sigma_px > 0.0 and len(pts) >= 4:
        x = gaussian_filter1d(pts[:, 0], config.smooth_sigma_px, mode="nearest")
        y = gaussian_filter1d(pts[:, 1], config.smooth_sigma_px, mode="nearest")
        smoothed = np.column_stack([x, y])
        smoothed[0] = pts[0]
        smoothed[-1] = pts[-1]
        pts = smoothed
    diffs = np.diff(pts, axis=0)
    segment_lengths = np.sqrt((diffs**2).sum(axis=1))
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total < config.min_stroke_length_px:
        return None
    count = max(2, int(round(total / config.resample_step_px)) + 1)
    targets = np.linspace(0.0, total, count)
    x = np.interp(targets, cumulative, pts[:, 0])
    y = np.interp(targets, cumulative, pts[:, 1])
    return np.column_stack([x, y])


def _fit_open_polyline(
    points: np.ndarray,
    config: ClassicalBaselineConfig,
    *,
    depth: int = 0,
) -> list[np.ndarray]:
    if len(points) < 2:
        return []
    total = _polyline_length(points)
    if total < config.min_stroke_length_px:
        return []
    try:
        controls, _fit_error = fit_cubic_to_polyline(points)
    except (ValueError, np.linalg.LinAlgError):
        return []
    sample_count = max(24, min(96, int(round(total / 1.5)) + 2))
    curve = sample_cubic_curve(controls, samples=sample_count)
    point_distances, _ = cKDTree(curve).query(points)
    curve_distances, _ = cKDTree(points).query(curve)
    max_index = int(np.argmax(point_distances))
    max_deviation = max(float(point_distances[max_index]), float(curve_distances.max()))
    if max_deviation <= config.tolerance_px or depth >= config.max_depth or len(points) <= 3:
        return [controls]
    split = max_index
    if split <= 0 or split >= len(points) - 1:
        split = len(points) // 2
    left = points[: split + 1]
    right = points[split:]
    if (
        _polyline_length(left) < config.min_stroke_length_px
        or _polyline_length(right) < config.min_stroke_length_px
    ):
        return [controls]
    return _fit_open_polyline(left, config, depth=depth + 1) + _fit_open_polyline(
        right, config, depth=depth + 1
    )


def _fit_closed_polyline(points: np.ndarray, config: ClassicalBaselineConfig) -> list[np.ndarray]:
    if len(points) < 4:
        return []
    core = points[:-1] if np.linalg.norm(points[0] - points[-1]) <= 1e-6 else points
    if len(core) < 4:
        return []
    mid = len(core) // 2
    first_arc = core[: mid + 1]
    second_arc = np.vstack([core[mid:], core[0:1]])
    return _fit_open_polyline(first_arc, config) + _fit_open_polyline(second_arc, config)


def vectorize_classical_mask(
    mask: np.ndarray,
    *,
    config: ClassicalBaselineConfig | None = None,
) -> StrokeDocument:
    """Skeletonize a boolean ink mask and fit adaptive cubic Bézier strokes."""
    cfg = config if config is not None else ClassicalBaselineConfig()
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("mask must be a non-empty 2D array")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    binary = arr.astype(bool) if arr.dtype == bool else arr > 0
    binary = _remove_small_components(binary, cfg.min_component_px)
    if not binary.any():
        return StrokeDocument(image_width=width, image_height=height, strokes=[])
    skeleton = skeletonize(binary)
    if not skeleton.any():
        return StrokeDocument(image_width=width, image_height=height, strokes=[])

    fitted: list[tuple[float, np.ndarray]] = []
    for points, closed in _trace_skeleton(skeleton):
        prepared = _prepare_polyline(points, closed=closed, config=cfg)
        if prepared is None:
            continue
        if closed:
            controls_list = _fit_closed_polyline(prepared, cfg)
        else:
            controls_list = _fit_open_polyline(prepared, cfg)
        for controls in controls_list:
            pts = np.asarray(controls, dtype=np.float64).copy()
            if pts.shape != (4, 2) or not np.isfinite(pts).all():
                continue
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width - 1))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height - 1))
            length = _polyline_length(sample_cubic_curve(pts, samples=12))
            if length < cfg.min_stroke_length_px:
                continue
            fitted.append((length, pts))

    fitted.sort(
        key=lambda item: (
            -item[0],
            float(item[1][0, 1]),
            float(item[1][0, 0]),
            float(item[1][3, 1]),
            float(item[1][3, 0]),
        )
    )
    if cfg.max_strokes is not None:
        fitted = fitted[: cfg.max_strokes]
    stroke_lists = [
        [[float(point[0]), float(point[1])] for point in points] for _, points in fitted
    ]
    return StrokeDocument.from_strokes(
        stroke_lists,
        image_width=width,
        image_height=height,
    )


def vectorize_classical_line_map(
    line_map: np.ndarray,
    *,
    config: ClassicalBaselineConfig | None = None,
) -> StrokeDocument:
    """Threshold an XDoG line map, then run the classical fitter."""
    cfg = config if config is not None else ClassicalBaselineConfig()
    arr = np.asarray(line_map, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("line_map must be a non-empty 2D array")
    clean = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return vectorize_classical_mask(clean >= cfg.line_threshold, config=cfg)


def vectorize_classical_image(
    rgb: np.ndarray,
    *,
    config: ClassicalBaselineConfig | None = None,
    xdog_kwargs: dict[str, Any] | None = None,
) -> StrokeDocument:
    """RGB image -> XDoG line map -> classical skeleton/cubic baseline."""
    cfg = config if config is not None else ClassicalBaselineConfig()
    line_map = extract_xdog_line_map(rgb, **dict(xdog_kwargs or {}))
    return vectorize_classical_line_map(line_map, config=cfg)


__all__ = [
    "ClassicalBaselineConfig",
    "vectorize_classical_image",
    "vectorize_classical_line_map",
    "vectorize_classical_mask",
]
