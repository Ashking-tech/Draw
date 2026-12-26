"""Synthetic 64x64 line-art patch generator (plan.md Phase 2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from dcomp.ml.data.raster import render_cubics_cv2

PATCH_SIZE = 64
PATCH_OVERLAP = 8
PATCH_STRIDE = PATCH_SIZE - PATCH_OVERLAP
MAX_STROKES = 10
VALID_SPLITS = ("train", "val", "test")
FAMILIES = ("curves", "junctions", "short_marks", "mixed")


@dataclass(frozen=True)
class SyntheticPatchConfig:
    patch_size: int = PATCH_SIZE
    overlap: int = PATCH_OVERLAP
    max_strokes: int = MAX_STROKES
    empty_probability: float = 0.12
    line_width_px: float = 2.0
    randomize_line_width: bool = False
    samples_per_segment: int = 12

    def __post_init__(self) -> None:
        if self.patch_size < 16:
            raise ValueError("patch_size must be >= 16")
        if not 0 <= self.overlap < self.patch_size:
            raise ValueError("overlap must be in [0, patch_size)")
        if not 1 <= self.max_strokes <= MAX_STROKES:
            raise ValueError(f"max_strokes must be in [1, {MAX_STROKES}]")
        if not 0.0 <= self.empty_probability < 1.0:
            raise ValueError("empty_probability must be in [0, 1)")
        if self.line_width_px <= 0:
            raise ValueError("line_width_px must be > 0")
        if self.samples_per_segment < 2:
            raise ValueError("samples_per_segment must be >= 2")

    @property
    def stride(self) -> int:
        return self.patch_size - self.overlap


@dataclass(frozen=True)
class SyntheticPatch:
    line_map: np.ndarray  # (S, S) float32 ink coverage
    strokes: np.ndarray  # (MAX_STROKES, 4, 2) float32 normalized [0, 1]
    valid: np.ndarray  # (MAX_STROKES,) bool
    family: str
    index: int
    split: str
    seed: int

    @property
    def stroke_count(self) -> int:
        return int(self.valid.sum())


def derive_patch_seed(seed: int, split: str, index: int) -> int:
    if split not in VALID_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {VALID_SPLITS}")
    if index < 0:
        raise ValueError("index must be >= 0")
    digest = hashlib.sha256(f"dcomp-patch:{int(seed)}:{split}:{int(index)}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _clip(points: np.ndarray, margin: float = 0.0) -> np.ndarray:
    lo = 0.0 + margin
    hi = 1.0 - margin
    return np.clip(points, lo, hi)


def _chain_to_cubics(points: list[np.ndarray]) -> list[np.ndarray]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return []
    out: list[np.ndarray] = []
    n = len(pts)
    for i in range(n - 1):
        p_prev = pts[max(i - 1, 0)]
        p0 = pts[i]
        p1 = pts[i + 1]
        p_next = pts[min(i + 2, n - 1)]
        c1 = p0 + (p1 - p_prev) / 6.0
        c2 = p1 - (p_next - p0) / 6.0
        out.append(np.stack([p0, c1, c2, p1], axis=0))
    return out


def _short_mark(rng: np.random.Generator) -> np.ndarray:
    p0 = rng.uniform(0.12, 0.88, size=2)
    angle = rng.uniform(-np.pi, np.pi)
    length = rng.uniform(0.06, 0.17)
    direction = np.array([np.cos(angle), np.sin(angle)])
    p3 = _clip(p0 + length * direction, 0.02)
    c1 = _clip(p0 + direction * length / 3 + rng.normal(0.0, 0.015, size=2), 0.01)
    c2 = _clip(p0 + direction * length * 2 / 3 + rng.normal(0.0, 0.015, size=2), 0.01)
    return np.stack([p0, c1, c2, p3], axis=0)


def _random_curve_stroke(rng: np.random.Generator) -> np.ndarray:
    p0 = rng.uniform(0.15, 0.85, size=2)
    angle = rng.uniform(-np.pi, np.pi)
    length = rng.uniform(0.18, 0.42)
    direction = np.array([np.cos(angle), np.sin(angle)])
    p3 = _clip(p0 + length * direction, 0.02)
    perp = np.array([-direction[1], direction[0]])
    bend = rng.uniform(-0.28, 0.28) * length
    c1 = _clip(p0 + direction * length / 3 + perp * bend + rng.normal(0, 0.015, 2), 0.01)
    c2 = _clip(p0 + direction * length * 2 / 3 + perp * bend + rng.normal(0, 0.015, 2), 0.01)
    return np.stack([p0, c1, c2, p3], axis=0)


def _curve_chain(rng: np.random.Generator, *, max_segments: int) -> list[np.ndarray]:
    count = int(rng.integers(1, min(3, max_segments) + 1))
    p = rng.uniform(0.25, 0.75, size=2)
    angle = rng.uniform(-np.pi, np.pi)
    pts = [p.copy()]
    for _ in range(count):
        angle += rng.uniform(-0.55, 0.55)
        step = rng.uniform(0.14, 0.24)
        p = _clip(p + step * np.array([np.cos(angle), np.sin(angle)]), 0.06)
        pts.append(p.copy())
    return _chain_to_cubics(pts)[:max_segments]


def _make_junction(rng: np.random.Generator, *, max_strokes: int) -> list[np.ndarray]:
    center = rng.uniform(0.35, 0.65, size=2)
    rays = int(rng.integers(2, 5))
    base_angle = rng.uniform(-np.pi, np.pi)
    out: list[np.ndarray] = []
    for r in range(rays):
        if len(out) >= max_strokes:
            break
        angle = base_angle + (2 * np.pi * r / rays) + rng.uniform(-0.35, 0.35)
        length = rng.uniform(0.14, 0.30)
        p_mid = _clip(
            center
            + 0.55 * length * np.array([np.cos(angle), np.sin(angle)])
            + rng.normal(0, 0.02, 2),
            0.03,
        )
        p_end = _clip(
            center
            + length * np.array([np.cos(angle + rng.uniform(-0.3, 0.3)), np.sin(angle)])
            + rng.normal(0, 0.015, 2),
            0.02,
        )
        chain = [center.copy()]
        if rng.random() < 0.5:
            chain.append(p_mid)
        chain.append(p_end)
        cubics = _chain_to_cubics(chain)
        for cubic in cubics:
            if len(out) >= max_strokes:
                break
            out.append(cubic)
    return out


def _generate_stroke_list(
    rng: np.random.Generator,
    *,
    family: str,
    cap: int,
) -> tuple[list[np.ndarray], str]:
    strokes: list[np.ndarray] = []
    if family == "curves":
        # 1-3 chains until approximately the cap is reached; keep random count.
        target = int(rng.integers(1, cap + 1))
        while len(strokes) < target:
            remaining = target - len(strokes)
            strokes.extend(_curve_chain(rng, max_segments=remaining))
            if len(strokes) < target and rng.random() < 0.25:
                strokes.append(_random_curve_stroke(rng))
        return strokes[:cap], family
    if family == "junctions":
        strokes = _make_junction(rng, max_strokes=cap)
        if len(strokes) < cap and rng.random() < 0.4:
            strokes.append(_short_mark(rng))
        return strokes[:cap], family
    if family == "short_marks":
        target = int(rng.integers(1, min(cap, 7) + 1))
        return [_short_mark(rng) for _ in range(target)], family
    # mixed: one curve chain + short marks and sometimes a junction piece.
    target = int(rng.integers(min(2, cap), cap + 1))
    strokes.extend(_curve_chain(rng, max_segments=max(1, min(3, target))))
    if len(strokes) < target and rng.random() < 0.6:
        strokes.extend(_make_junction(rng, max_strokes=min(3, target - len(strokes))))
    while len(strokes) < target:
        if rng.random() < 0.5:
            strokes.append(_short_mark(rng))
        else:
            strokes.append(_random_curve_stroke(rng))
    return strokes[:cap], "mixed"


def generate_patch(
    index: int,
    *,
    split: str = "train",
    seed: int = 0,
    config: SyntheticPatchConfig | None = None,
    family: str | None = None,
) -> SyntheticPatch:
    """Deterministically generate one synthetic patch from seed/split/index."""
    cfg = config or SyntheticPatchConfig()
    if family is not None and family not in (*FAMILIES, "empty"):
        raise ValueError(f"unknown family {family!r}")
    derived = derive_patch_seed(seed, split, index)
    rng = np.random.default_rng(derived)
    cap = int(cfg.max_strokes)
    chosen_family = family if family is not None else str(rng.choice(FAMILIES))
    is_empty = chosen_family == "empty" or (family is None and rng.random() < cfg.empty_probability)
    if is_empty:
        return SyntheticPatch(
            line_map=np.zeros((cfg.patch_size, cfg.patch_size), dtype=np.float32),
            strokes=np.zeros((MAX_STROKES, 4, 2), dtype=np.float32),
            valid=np.zeros((MAX_STROKES,), dtype=bool),
            family="empty",
            index=int(index),
            split=split,
            seed=derived,
        )
    strokes, actual_family = _generate_stroke_list(rng, family=chosen_family, cap=cap)
    if not strokes:
        strokes = [_short_mark(rng)]
    strokes = strokes[:cap]
    stacked = np.stack([_clip(s, 0.0) for s in strokes], axis=0).astype(np.float32)
    n = len(stacked)
    padded = np.zeros((MAX_STROKES, 4, 2), dtype=np.float32)
    padded[:n] = stacked
    valid = np.zeros((MAX_STROKES,), dtype=bool)
    valid[:n] = True
    line_width = float(cfg.line_width_px)
    if cfg.randomize_line_width:
        line_width = float(rng.integers(1, 4))
    line_map = render_cubics_cv2(
        padded,
        height=cfg.patch_size,
        width=cfg.patch_size,
        valid=valid,
        line_width_px=line_width,
        samples_per_segment=cfg.samples_per_segment,
    )
    return SyntheticPatch(
        line_map=line_map.astype(np.float32),
        strokes=padded,
        valid=valid,
        family=actual_family,
        index=int(index),
        split=split,
        seed=derived,
    )


def iter_patches(
    count: int,
    *,
    split: str = "train",
    seed: int = 0,
    config: SyntheticPatchConfig | None = None,
) -> SyntheticPatch:
    for index in range(int(count)):
        yield generate_patch(index, split=split, seed=seed, config=config)


def collate_patches(patches: list[SyntheticPatch]) -> dict[str, np.ndarray]:
    if not patches:
        raise ValueError("cannot collate an empty patch list")
    return {
        "line_map": np.stack([p.line_map for p in patches], axis=0)[:, None, :, :].astype(
            np.float32
        ),
        "strokes": np.stack([p.strokes for p in patches], axis=0).astype(np.float32),
        "valid": np.stack([p.valid for p in patches], axis=0).astype(bool),
        "family": np.asarray([p.family for p in patches]),
    }


def generate_patch_pool(
    count: int,
    *,
    split: str = "train",
    seed: int = 0,
    config: SyntheticPatchConfig | None = None,
) -> dict[str, np.ndarray]:
    return collate_patches(list(iter_patches(count, split=split, seed=seed, config=config)))


def tile_origins(
    length: int, *, patch_size: int = PATCH_SIZE, stride: int = PATCH_STRIDE
) -> list[int]:
    """Return patch origins covering ``length``; final patch shifts inside the edge."""
    if length < 1:
        raise ValueError("length must be >= 1")
    if patch_size < 2 or not 1 <= stride <= patch_size:
        raise ValueError("invalid patch_size/stride")
    if length <= patch_size:
        return [0]
    origins = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if origins[-1] != last:
        origins.append(last)
    return origins


def patches_to_torch(batch: dict[str, Any], *, device: Any = None) -> dict[str, Any]:
    """Convert a numpy collated batch to torch tensors (lazy torch import)."""
    import torch

    return {
        "line_map": torch.from_numpy(np.asarray(batch["line_map"], dtype=np.float32)).to(device),
        "strokes": torch.from_numpy(np.asarray(batch["strokes"], dtype=np.float32)).to(device),
        "valid": torch.from_numpy(np.asarray(batch["valid"], dtype=bool)).to(device),
    }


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
    "patches_to_torch",
    "tile_origins",
]
