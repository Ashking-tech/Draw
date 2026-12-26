"""Load prepared real-image patch pools saved by ``prepare_anime_dataset.py``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dcomp.fit.cubic import sample_cubic_curve
from dcomp.ir.strokes import StrokeDocument
from dcomp.ml.data.patches import MAX_STROKES, PATCH_SIZE

PATCH_POOL_KEYS = ("line_map", "strokes", "valid")


def extract_patch_strokes(
    document: StrokeDocument,
    origin_x: int,
    origin_y: int,
    *,
    patch_size: int = PATCH_SIZE,
    max_strokes: int = MAX_STROKES,
    min_clipped_length_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (strokes[MAX_STROKES,4,2], valid[MAX_STROKES]) for one patch.

    Full-image strokes are clipped to the patch, ranked by clipped length, and
    kept up to ``max_strokes``. Output coordinates are normalized to ``[0, 1]``
    relative to the patch.
    """
    if patch_size < 2:
        raise ValueError("patch_size must be >= 2")
    if max_strokes < 1:
        raise ValueError("max_strokes must be >= 1")
    if min_clipped_length_px < 0.0:
        raise ValueError("min_clipped_length_px must be >= 0")
    scale = float(patch_size - 1)
    patch_max_x = float(origin_x) + scale
    patch_max_y = float(origin_y) + scale
    ranked: list[tuple[float, float, float, np.ndarray]] = []
    for stroke in document.strokes:
        points = np.asarray(stroke.points, dtype=np.float64)
        sampled = sample_cubic_curve(points, samples=24)
        inside = (
            (sampled[:, 0] >= origin_x - 1.0)
            & (sampled[:, 0] <= patch_max_x + 1.0)
            & (sampled[:, 1] >= origin_y - 1.0)
            & (sampled[:, 1] <= patch_max_y + 1.0)
        )
        if not bool(inside.any()):
            continue
        normalized = points - np.array([float(origin_x), float(origin_y)], dtype=np.float64)
        clipped = np.clip(normalized / scale, 0.0, 1.0)
        clipped_px = sample_cubic_curve(clipped, samples=20) * scale
        diffs = np.diff(clipped_px, axis=0)
        length = float(np.sqrt((diffs**2).sum(axis=1)).sum())
        if length < min_clipped_length_px:
            continue
        ranked.append((length, float(clipped[0, 1]), float(clipped[0, 0]), clipped))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    strokes = np.zeros((max_strokes, 4, 2), dtype=np.float32)
    valid = np.zeros((max_strokes,), dtype=bool)
    for index, item in enumerate(ranked[:max_strokes]):
        strokes[index] = item[3].astype(np.float32)
        valid[index] = True
    return strokes, valid


def load_patch_pool(
    path: str | Path,
    *,
    max_patches: int = 0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Load and validate ``patches_{split}.npz``.

    Returns float32 ``line_map`` ``(N, 1, S, S)``, float32 ``strokes``
    ``(N, 10, 4, 2)``, and bool ``valid`` ``(N, 10)``. ``max_patches=0`` keeps
    all patches; a positive cap selects a deterministic random subset.
    """
    if max_patches < 0:
        raise ValueError("max_patches must be >= 0")
    archive_path = Path(path)
    if not archive_path.is_file():
        raise ValueError(f"patch pool does not exist: {archive_path}")
    with np.load(archive_path, allow_pickle=False) as archive:
        missing = [key for key in PATCH_POOL_KEYS if key not in archive.files]
        if missing:
            raise ValueError(f"{archive_path} is missing arrays: {', '.join(missing)}")
        pool = {key: np.asarray(archive[key]) for key in PATCH_POOL_KEYS}

    line_map = pool["line_map"]
    strokes = pool["strokes"]
    valid = pool["valid"]
    if line_map.ndim != 4 or line_map.shape[1] != 1:
        raise ValueError(
            f"{archive_path}: line_map must have shape (N, 1, S, S), got {line_map.shape}"
        )
    count, _, height, width = line_map.shape
    if height != width:
        raise ValueError(f"{archive_path}: line_map patches must be square, got {height}x{width}")
    if count < 1:
        raise ValueError(f"{archive_path}: patch pool is empty")
    if strokes.shape != (count, 10, 4, 2):
        raise ValueError(
            f"{archive_path}: strokes must have shape ({count}, 10, 4, 2), got {strokes.shape}"
        )
    if valid.shape != (count, 10):
        raise ValueError(f"{archive_path}: valid must have shape ({count}, 10), got {valid.shape}")

    clean = {
        "line_map": np.asarray(line_map, dtype=np.float32),
        "strokes": np.asarray(strokes, dtype=np.float32),
        "valid": np.asarray(valid, dtype=bool),
    }
    if max_patches > 0 and count > max_patches:
        rng = np.random.default_rng(int(seed))
        indices = np.sort(rng.choice(count, size=max_patches, replace=False))
        clean = {key: values[indices] for key, values in clean.items()}
    return clean


__all__ = ["PATCH_POOL_KEYS", "extract_patch_strokes", "load_patch_pool"]
