"""Shared open-curve cubic Bézier fitting primitives."""

from __future__ import annotations

import numpy as np


def sample_cubic_curve(points: np.ndarray, *, samples: int = 24) -> np.ndarray:
    """Sample a cubic Bézier ``(4, 2)`` into ``(samples, 2)`` points."""
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    t = np.linspace(0.0, 1.0, max(2, int(samples)), dtype=np.float64)[:, None]
    u = 1.0 - t
    return (u**3) * p[0] + 3.0 * (u**2) * t * p[1] + 3.0 * u * (t**2) * p[2] + (t**3) * p[3]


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


__all__ = ["fit_cubic_to_polyline", "sample_cubic_curve"]
