"""Load prepared real-image patch pools saved by ``prepare_anime_dataset.py``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PATCH_POOL_KEYS = ("line_map", "strokes", "valid")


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


__all__ = ["PATCH_POOL_KEYS", "load_patch_pool"]
