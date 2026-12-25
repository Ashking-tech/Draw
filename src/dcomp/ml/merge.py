"""Patch-stroke seam merging / duplicate removal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PatchStroke:
    """One predicted cubic in full-image pixel coordinates."""

    points: np.ndarray  # (4, 2) global pixel coords
    existence: float
    origin: tuple[int, int]  # source patch origin (x, y)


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


def merge_patch_strokes(
    candidates: list[PatchStroke],
    *,
    dedupe_tolerance_px: float = 2.5,
    max_strokes: int | None = None,
    samples: int = 12,
    min_length_px: float = 1.5,
) -> list[PatchStroke]:
    """Remove duplicate predictions from overlapping patches.

    Candidates are considered highest-existence first.  Two curves are
    duplicates when both directions of their sampled-polyline mean distance
    are within ``dedupe_tolerance_px``.  Orientation does not matter.
    """
    if dedupe_tolerance_px < 0:
        raise ValueError("dedupe_tolerance_px must be >= 0")
    if max_strokes is not None and max_strokes < 0:
        raise ValueError("max_strokes must be >= 0")
    prepared: list[tuple[PatchStroke, np.ndarray, np.ndarray, np.ndarray]] = []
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
        prepared.append((candidate, sampled, bbox, bbox.copy()))
    prepared.sort(key=lambda item: -float(item[0].existence))

    kept: list[tuple[PatchStroke, np.ndarray, np.ndarray]] = []
    tol = float(dedupe_tolerance_px)
    for candidate, sampled, bbox, _ in prepared:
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
    result = [item[0] for item in kept]
    if max_strokes is not None:
        result = result[: int(max_strokes)]
    return result


__all__ = ["PatchStroke", "merge_patch_strokes", "sample_cubic_pixels"]
