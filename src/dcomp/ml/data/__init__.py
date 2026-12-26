"""Synthetic patch data utilities."""

from dcomp.ml.data.patches import (
    FAMILIES,
    MAX_STROKES,
    PATCH_OVERLAP,
    PATCH_SIZE,
    PATCH_STRIDE,
    SyntheticPatch,
    SyntheticPatchConfig,
    collate_patches,
    derive_patch_seed,
    generate_patch,
    generate_patch_pool,
    iter_patches,
    tile_origins,
)
from dcomp.ml.data.raster import render_cubics_cv2, sample_cubic_np

__all__ = [
    "FAMILIES",
    "MAX_STROKES",
    "PATCH_OVERLAP",
    "PATCH_SIZE",
    "PATCH_STRIDE",
    "SyntheticPatch",
    "SyntheticPatchConfig",
    "collate_patches",
    "derive_patch_seed",
    "generate_patch",
    "generate_patch_pool",
    "iter_patches",
    "render_cubics_cv2",
    "sample_cubic_np",
    "tile_origins",
]
