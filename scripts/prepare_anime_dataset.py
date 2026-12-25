#!/usr/bin/env python3
"""Curate a show-level anime split and save classical cubic-label patch dataset.

Steps:
1. Group images by show folder and split whole shows into train/val/test.
2. Sample images evenly across each split's shows (seeded, reproducible).
3. Extract XDoG line maps + classical cubic labels, tile 64x64 patches
   (stride 56), save normalized labels under data/real_patches/<name>/.

Original images are never moved or modified; the manifest records relative
paths and SHA-256 hashes (including a frozen test hash list).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dcomp.fit.classical import (
    ClassicalBaselineConfig,
    vectorize_classical_line_map,
)
from dcomp.fit.cubic import sample_cubic_curve
from dcomp.ir.strokes import StrokeDocument
from dcomp.ml.data.patches import MAX_STROKES, PATCH_SIZE, PATCH_STRIDE, tile_origins
from dcomp.preprocess.resize import preprocess_image
from dcomp.trace.xdog import extract_xdog_line_map

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class PrepConfig:
    patch_size: int = PATCH_SIZE
    stride: int = PATCH_STRIDE
    max_side: int = 512
    line_threshold: float = 0.35
    tolerance_px: float = 1.5
    min_clipped_stroke_length_px: float = 2.0
    empty_fraction: float = 0.10
    empty_reservoir_cap: int = 5000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.patch_size < 16:
            raise ValueError("patch_size must be >= 16")
        if not 1 <= self.stride <= self.patch_size:
            raise ValueError("stride must be in [1, patch_size]")
        if self.max_side < self.patch_size:
            raise ValueError("max_side must be >= patch_size")
        if not 0.0 <= self.line_threshold <= 1.0:
            raise ValueError("line_threshold must be in [0, 1]")
        if self.tolerance_px <= 0.0:
            raise ValueError("tolerance_px must be > 0")
        if self.min_clipped_stroke_length_px < 0.0:
            raise ValueError("min_clipped_stroke_length_px must be >= 0")
        if not 0.0 <= self.empty_fraction <= 1.0:
            raise ValueError("empty_fraction must be in [0, 1]")
        if self.empty_reservoir_cap < 1:
            raise ValueError("empty_reservoir_cap must be >= 1")


@dataclass(frozen=True)
class SplitSelection:
    train: list[tuple[str, Path]]
    val: list[tuple[str, Path]]
    test: list[tuple[str, Path]]
    shows: dict[str, list[str]]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_show_images(data_dir: Path) -> dict[str, list[Path]]:
    if not data_dir.is_dir():
        raise ValueError(f"data directory does not exist: {data_dir}")
    shows: dict[str, list[Path]] = {}
    for show_dir in sorted(data_dir.iterdir(), key=lambda path: path.name):
        if not show_dir.is_dir():
            continue
        files = sorted(
            (
                path
                for path in show_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.relative_to(show_dir).as_posix(),
        )
        if files:
            shows[show_dir.name] = files
    if len(shows) < 3:
        raise ValueError(f"need at least 3 show folders with images under {data_dir}")
    return shows


def _sample_round_robin(
    shows: dict[str, list[Path]],
    show_names: list[str],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[str, Path]]:
    if count <= 0:
        return []
    pools: dict[str, list[Path]] = {}
    for name in show_names:
        files = shows[name]
        order = rng.permutation(len(files))
        pools[name] = [files[int(i)] for i in order]
    selected: list[tuple[str, Path]] = []
    while len(selected) < count:
        progressed = False
        for name in show_names:
            if len(selected) >= count:
                break
            if pools[name]:
                selected.append((name, pools[name].pop()))
                progressed = True
        if not progressed:
            break
    if len(selected) < count:
        raise ValueError(
            f"requested {count} images but only {len(selected)} available across "
            f"{len(show_names)} shows"
        )
    return selected


def choose_split_images(
    shows: dict[str, list[Path]],
    *,
    train_images: int,
    val_images: int,
    test_images: int,
    val_shows: int,
    test_shows: int,
    seed: int,
) -> SplitSelection:
    if train_images < 1:
        raise ValueError("train_images must be >= 1")
    if val_images < 0 or test_images < 0:
        raise ValueError("val_images and test_images must be >= 0")
    if val_images > 0 and val_shows < 1:
        raise ValueError("val_shows must be >= 1 when val_images > 0")
    if test_images > 0 and test_shows < 1:
        raise ValueError("test_shows must be >= 1 when test_images > 0")
    show_names = sorted(shows.keys())
    held_out = val_shows + test_shows
    if held_out >= len(show_names):
        raise ValueError(
            f"val_shows + test_shows ({held_out}) must leave at least one training show"
        )
    rng = np.random.default_rng(int(seed))
    shuffled = [show_names[int(i)] for i in rng.permutation(len(show_names))]
    test_show_names = sorted(shuffled[:test_shows])
    val_show_names = sorted(shuffled[test_shows : test_shows + val_shows])
    train_show_names = sorted(shuffled[test_shows + val_shows :])

    return SplitSelection(
        train=_sample_round_robin(shows, train_show_names, train_images, rng),
        val=_sample_round_robin(shows, val_show_names, val_images, rng),
        test=_sample_round_robin(shows, test_show_names, test_images, rng),
        shows={
            "train": train_show_names,
            "val": val_show_names,
            "test": test_show_names,
        },
    )


def extract_patch_strokes(
    document: StrokeDocument,
    origin_x: int,
    origin_y: int,
    *,
    patch_size: int = PATCH_SIZE,
    max_strokes: int = MAX_STROKES,
    min_clipped_length_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (strokes[MAX_STROKES,4,2], valid[MAX_STROKES]) for one patch."""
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


def _process_image(task: tuple[str, str, PrepConfig]) -> dict[str, Any]:
    data_dir_str, relative_path, cfg = task
    relative = Path(relative_path)
    try:
        raw = (Path(data_dir_str) / relative).read_bytes()
        digest = _sha256_bytes(raw)
        with Image.open(io.BytesIO(raw)) as opened:
            original_width, original_height = opened.size
            image = preprocess_image(opened, max_side=cfg.max_side)
        rgb = np.asarray(image, dtype=np.uint8)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        line_map = extract_xdog_line_map(rgb).astype(np.float32)
        baseline_cfg = ClassicalBaselineConfig(
            line_threshold=cfg.line_threshold,
            tolerance_px=cfg.tolerance_px,
            max_strokes=None,
        )
        document = vectorize_classical_line_map(line_map, config=baseline_cfg)

        pad_height = max(height, cfg.patch_size)
        pad_width = max(width, cfg.patch_size)
        padded = np.zeros((pad_height, pad_width), dtype=np.float32)
        padded[:height, :width] = line_map
        origins_x = tile_origins(width, patch_size=cfg.patch_size, stride=cfg.stride)
        origins_y = tile_origins(height, patch_size=cfg.patch_size, stride=cfg.stride)

        nonempty: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
        empties: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
        for origin_y in origins_y:
            for origin_x in origins_x:
                patch_input = padded[
                    origin_y : origin_y + cfg.patch_size,
                    origin_x : origin_x + cfg.patch_size,
                ].copy()
                strokes, valid = extract_patch_strokes(
                    document,
                    origin_x,
                    origin_y,
                    patch_size=cfg.patch_size,
                    min_clipped_length_px=cfg.min_clipped_stroke_length_px,
                )
                record = (patch_input, strokes, valid, origin_x, origin_y)
                if bool(valid.any()):
                    nonempty.append(record)
                else:
                    empties.append(record)

        return {
            "rel": relative.as_posix(),
            "error": None,
            "sha256": digest,
            "original_size": [int(original_width), int(original_height)],
            "processed_size": [width, height],
            "full_strokes": len(document.strokes),
            "nonempty": nonempty,
            "empties": empties,
        }
    except Exception as exc:  # keep one corrupt image from aborting the dataset
        return {
            "rel": relative.as_posix(),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _merge_patch_records(
    results: list[dict[str, Any]],
    *,
    cfg: PrepConfig,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    nonempty: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    empty_reservoir: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    empty_seen = 0
    for result in results:
        if result.get("error"):
            continue
        nonempty.extend(result["nonempty"])
        for record in result["empties"]:
            empty_seen += 1
            if len(empty_reservoir) < cfg.empty_reservoir_cap:
                empty_reservoir.append(record)
            else:
                slot = int(rng.integers(0, empty_seen))
                if slot < cfg.empty_reservoir_cap:
                    empty_reservoir[slot] = record
    target_empty = min(
        len(empty_reservoir),
        int(round(len(nonempty) * cfg.empty_fraction)),
    )
    if target_empty > 0:
        chosen = np.sort(rng.choice(len(empty_reservoir), size=target_empty, replace=False))
        empties = [empty_reservoir[int(index)] for index in chosen]
    else:
        empties = []
    records = nonempty + empties
    if records:
        order = rng.permutation(len(records))
        records = [records[int(index)] for index in order]
    count = len(records)
    line_maps = np.zeros((count, 1, cfg.patch_size, cfg.patch_size), dtype=np.float32)
    strokes = np.zeros((count, MAX_STROKES, 4, 2), dtype=np.float32)
    valid = np.zeros((count, MAX_STROKES), dtype=bool)
    origin_x = np.zeros((count,), dtype=np.int32)
    origin_y = np.zeros((count,), dtype=np.int32)
    for index, (line_patch, patch_strokes, patch_valid, ox, oy) in enumerate(records):
        line_maps[index, 0] = line_patch
        strokes[index] = patch_strokes
        valid[index] = patch_valid
        origin_x[index] = ox
        origin_y[index] = oy
    arrays = {
        "line_map": line_maps,
        "strokes": strokes,
        "valid": valid,
        "origin_x": origin_x,
        "origin_y": origin_y,
    }
    stats = {
        "nonempty_patches": len(nonempty),
        "empty_candidates": empty_seen,
        "empty_patches_kept": len(empties),
        "patches": count,
    }
    return arrays, stats


def _process_selected(
    selected: list[tuple[str, Path]],
    *,
    data_dir: Path,
    cfg: PrepConfig,
    workers: int,
    split: str,
) -> list[dict[str, Any]]:
    tasks = [(str(data_dir), path.relative_to(data_dir).as_posix(), cfg) for _, path in selected]
    if not tasks:
        return []
    if workers <= 1:
        results = []
        for done, task in enumerate(tasks, 1):
            results.append(_process_image(task))
            if done % 25 == 0 or done == len(tasks):
                print(f"  {split}: {done}/{len(tasks)} images", flush=True)
        return results
    results: list[dict[str, Any] | None] = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_image, task): i for i, task in enumerate(tasks)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            if done % 25 == 0 or done == len(tasks):
                print(f"  {split}: {done}/{len(tasks)} images", flush=True)
    return [result for result in results if result is not None]


def prepare_dataset(
    *,
    data_dir: Path,
    out_dir: Path,
    train_images: int,
    val_images: int,
    test_images: int,
    val_shows: int,
    test_shows: int,
    cfg: PrepConfig,
    workers: int = 1,
) -> dict[str, Any]:
    started = time.perf_counter()
    shows = list_show_images(data_dir)
    selection = choose_split_images(
        shows,
        train_images=train_images,
        val_images=val_images,
        test_images=test_images,
        val_shows=val_shows,
        test_shows=test_shows,
        seed=cfg.seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_splits: dict[str, list[dict[str, Any]]] = {}
    patch_stats: dict[str, dict[str, int]] = {}
    for split_index, split in enumerate(SPLITS):
        selected = getattr(selection, split)
        print(
            f"{split}: {len(selected)} selected images across {len(selection.shows[split])} shows",
            flush=True,
        )
        results = _process_selected(
            selected,
            data_dir=data_dir,
            cfg=cfg,
            workers=workers,
            split=split,
        )
        split_entries: list[dict[str, Any]] = []
        show_by_filename = {path.relative_to(data_dir).as_posix(): show for show, path in selected}
        nonempty_count = 0
        empty_count = 0
        for result in results:
            relative = result["rel"]
            if result.get("error"):
                print(f"  warning: skipped {relative}: {result['error']}", file=sys.stderr)
                continue
            nonempty_count += len(result["nonempty"])
            empty_count += len(result["empties"])
            split_entries.append(
                {
                    "path": relative,
                    "show": show_by_filename[relative],
                    "sha256": result["sha256"],
                    "original_size": result["original_size"],
                    "processed_size": result["processed_size"],
                    "full_strokes": int(result["full_strokes"]),
                }
            )
        arrays, stats = _merge_patch_records(
            results,
            cfg=cfg,
            rng=np.random.default_rng(cfg.seed + 1000 + split_index * 101),
        )
        patch_path = out_dir / f"patches_{split}.npz"
        np.savez_compressed(patch_path, **arrays)
        manifest_splits[split] = split_entries
        patch_stats[split] = stats
        print(
            f"  wrote {patch_path}: {stats['patches']} patches "
            f"({stats['nonempty_patches']} non-empty, {stats['empty_patches_kept']} empty; "
            f"{len(split_entries)} images)",
            flush=True,
        )

    train_shows = set(selection.shows["train"])
    val_shows_set = set(selection.shows["val"])
    test_shows_set = set(selection.shows["test"])
    assert not (train_shows & val_shows_set)
    assert not (train_shows & test_shows_set)
    assert not (val_shows_set & test_shows_set)

    manifest = {
        "version": 1,
        "created_unix": int(time.time()),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "selection": {
            "train_images": train_images,
            "val_images": val_images,
            "test_images": test_images,
            "val_shows": val_shows,
            "test_shows": test_shows,
            "seed": cfg.seed,
        },
        "config": asdict(cfg),
        "shows": selection.shows,
        "images": manifest_splits,
        "patches": patch_stats,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hash_lines = [f"{entry['sha256']}  {entry['path']}\n" for entry in manifest_splits["test"]]
    (out_dir / "test_hashes.sha256").write_text("".join(hash_lines), encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'} and {out_dir / 'test_hashes.sha256'}", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/anime_images"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/real_patches/anime_v1"))
    parser.add_argument("--train-images", type=int, default=1000)
    parser.add_argument("--val-images", type=int, default=150)
    parser.add_argument("--test-images", type=int, default=100)
    parser.add_argument("--val-shows", type=int, default=10)
    parser.add_argument("--test-shows", type=int, default=15)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--tolerance", type=float, default=1.5)
    parser.add_argument("--empty-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for image processing (1 = sequential).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    cfg = PrepConfig(
        max_side=args.max_side,
        line_threshold=args.threshold,
        tolerance_px=args.tolerance,
        empty_fraction=args.empty_fraction,
        seed=args.seed,
    )
    prepare_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        train_images=args.train_images,
        val_images=args.val_images,
        test_images=args.test_images,
        val_shows=args.val_shows,
        test_shows=args.test_shows,
        cfg=cfg,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
