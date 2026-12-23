"""Post-k-means cleanup: smooth ambiguous pixels, merge near-duplicates, drop tiny layers."""

from __future__ import annotations

import numpy as np

from dcomp.quantize.lab import delta_e

MERGE_DELTA = 2.5
MIN_AREA_FRAC = 0.002


def _recompute_centers(labels: np.ndarray, lab: np.ndarray, k: int) -> np.ndarray:
    centers = np.zeros((k, 3), dtype=np.float64)
    flat_labels = labels.reshape(-1)
    flat_lab = lab.reshape(-1, 3)
    for i in range(k):
        mask = flat_labels == i
        if mask.any():
            centers[i] = flat_lab[mask].mean(axis=0)
    return centers


def _smooth_ambiguous(
    labels: np.ndarray, lab: np.ndarray, centers: np.ndarray, merge_delta: float
) -> np.ndarray:
    """3x3 majority vote only where nearest and second-nearest colors are close."""
    if len(centers) < 2:
        return labels
    h, w = labels.shape
    dists = ((lab[:, :, None, :] - centers[None, None, :, :]) ** 2).sum(axis=3)
    part = np.partition(dists, 1, axis=2)
    gap = np.sqrt(part[:, :, 1]) - np.sqrt(part[:, :, 0])
    ambiguous = gap < merge_delta
    if not ambiguous.any():
        return labels

    n = len(centers)
    padded = np.pad(labels, 1, mode="edge")
    counts = np.zeros((n, h, w), dtype=np.uint8)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            shifted = padded[dy : dy + h, dx : dx + w]
            for cls in range(n):
                counts[cls] += shifted == cls
    majority = counts.argmax(axis=0).astype(np.uint8)
    return np.where(ambiguous, majority, labels)


def _merge_near_duplicates(
    labels: np.ndarray, centers: np.ndarray, merge_delta: float
) -> tuple[np.ndarray, np.ndarray]:
    k = len(centers)
    alive = [True] * k
    mapping = list(range(k))
    for i in range(k):
        if not alive[i]:
            continue
        for j in range(i + 1, k):
            if not alive[j]:
                continue
            if delta_e(centers[i], centers[j]) < merge_delta:
                alive[j] = False
                mapping[j] = i
    remap = np.zeros(k, dtype=np.uint8)
    kept: list[int] = []
    for old in range(k):
        new = mapping[old]
        if new == old:
            remap[old] = len(kept)
            kept.append(old)
        else:
            remap[old] = remap[new]
    labels = remap[labels]
    centers = centers[kept]
    return labels, centers


def _drop_tiny_layers(
    labels: np.ndarray, lab: np.ndarray, centers: np.ndarray, min_area_frac: float
) -> tuple[np.ndarray, np.ndarray]:
    total = labels.size
    threshold = max(1.0, min_area_frac * total)
    counts = np.bincount(labels.reshape(-1), minlength=len(centers))
    keep = [i for i in range(len(centers)) if counts[i] >= threshold]
    if not keep:
        keep = [int(counts.argmax())]
    if len(keep) == len(centers):
        return labels, centers

    drop = [i for i in range(len(centers)) if i not in keep]
    kept_centers = centers[keep]
    compact = np.zeros(len(centers), dtype=np.uint8)
    for new_idx, old_idx in enumerate(keep):
        compact[old_idx] = new_idx
    drop_mask = np.isin(labels.reshape(-1), drop)
    labels = compact[labels]
    if drop_mask.any():
        flat_labels = labels.reshape(-1).copy()
        pts = lab.reshape(-1, 3)[drop_mask]
        d = ((pts[:, None, :] - kept_centers[None, :, :]) ** 2).sum(axis=2)
        nearest = np.asarray(keep, dtype=np.uint8)[d.argmin(axis=1)]
        flat_labels[drop_mask] = compact[nearest]
        labels = flat_labels.reshape(labels.shape)
    return labels, kept_centers


def cleanup_labels(
    labels: np.ndarray,
    centers: np.ndarray,
    lab: np.ndarray,
    *,
    seed: int = 0,
    merge_delta: float = MERGE_DELTA,
    min_area_frac: float = MIN_AREA_FRAC,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the M1 cleanup passes and return contiguous labels + centers."""
    del seed  # smoothing is deterministic
    labels = _smooth_ambiguous(labels, lab, centers, merge_delta)
    centers = _recompute_centers(labels, lab, len(centers))

    labels, centers = _merge_near_duplicates(labels, centers, merge_delta)
    labels, centers = _drop_tiny_layers(labels, lab, centers, min_area_frac)
    centers = _recompute_centers(labels, lab, len(centers))

    # Drop any empty clusters produced by relabeling and compact indices.
    occupied = [i for i in range(len(centers)) if (labels == i).any()]
    remap = np.zeros(len(centers), dtype=np.uint8)
    remap[occupied] = np.arange(len(occupied), dtype=np.uint8)
    labels = remap[labels]
    centers = centers[occupied]
    return labels, centers
