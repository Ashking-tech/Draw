#!/usr/bin/env python3
"""Evaluate model checkpoints and the classical baseline on frozen anime images.

Reads the manifest written by ``prepare_anime_dataset.py``, verifies every
selected split image SHA-256 hash, runs XDoG + full-image vectorization, and
scores rendered curves against the extracted line mask (Chamfer, F1@1/2px).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dcomp.evaluate.stroke_metrics import score_rendered_mask
from dcomp.fit.classical import (
    ClassicalBaselineConfig,
    vectorize_classical_line_map,
)
from dcomp.ml.inference import load_stroke_model, vectorize_line_map
from dcomp.preprocess.resize import preprocess_image
from dcomp.render.strokes import rasterize_stroke_document
from dcomp.trace.xdog import extract_xdog_line_map

DEFAULT_MODEL_CANDIDATES = (
    ("synthetic", Path("checkpoints/synthetic/scaled/model.pt")),
    ("anime_v1", Path("checkpoints/real/anime_v1/model.pt")),
)
SUMMARY_KEYS = (
    "stroke_count",
    "f1_at_1px",
    "f1_at_2px",
    "precision_at_2px",
    "recall_at_2px",
    "chamfer_distance_px",
    "runtime_ms",
)


def parse_model_spec(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--model must be NAME=PATH, got {raw!r}")
    name, path_text = raw.split("=", 1)
    name = name.strip()
    path_text = path_text.strip()
    if not name or not path_text:
        raise ValueError(f"--model must be NAME=PATH, got {raw!r}")
    return name, Path(path_text)


def resolve_model_specs(raw_specs: list[str] | None) -> list[tuple[str, Path]]:
    if raw_specs:
        specs = [parse_model_spec(raw) for raw in raw_specs]
    else:
        specs = [(name, path) for name, path in DEFAULT_MODEL_CANDIDATES if path.is_file()]
    names = [name for name, _ in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate model names: {names}")
    for name, path in specs:
        if not path.is_file():
            raise ValueError(f"model {name!r} checkpoint does not exist: {path}")
    return specs


def verify_manifest_hashes(entries: list[dict[str, Any]], data_root: Path) -> int:
    for entry in entries:
        relative = entry["path"]
        expected = entry["sha256"]
        path = data_root / relative
        if not path.is_file():
            raise ValueError(f"manifest image is missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {relative}: {actual} != {expected}")
    return len(entries)


def summarize_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"images": len(rows), "mean": {}, "median": {}}
    if not rows:
        return summary
    for key in SUMMARY_KEYS:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary["mean"][key] = float(values.mean())
        summary["median"][key] = float(np.median(values))
    return summary


def _score_document(
    document: Any,
    *,
    height: int,
    width: int,
    target_mask: np.ndarray,
    runtime_ms: float,
    candidate_strokes: int | None = None,
) -> dict[str, Any]:
    coverage = rasterize_stroke_document(
        document,
        height=height,
        width=width,
        stroke_width=1.6,
    )
    score = score_rendered_mask(
        coverage >= 0.25,
        target_mask,
        stroke_count=len(document.strokes),
        render_ms=runtime_ms,
    )
    record: dict[str, Any] = {
        "stroke_count": int(len(document.strokes)),
        "f1_at_1px": float(score.f1_at_1px),
        "f1_at_2px": float(score.f1_at_2px),
        "precision_at_2px": float(score.precision_at_2px),
        "recall_at_2px": float(score.recall_at_2px),
        "chamfer_distance_px": float(score.chamfer_distance_px),
        "runtime_ms": float(runtime_ms),
    }
    if candidate_strokes is not None:
        record["candidate_strokes"] = int(candidate_strokes)
    return record


def evaluate_split(
    *,
    manifest_path: Path,
    data_root: Path | None,
    split: str,
    model_specs: list[tuple[str, Path]],
    include_baseline: bool,
    max_strokes: int,
    threshold: float,
    max_side: int,
    device: str,
    max_images: int = 0,
) -> dict[str, Any]:
    if max_strokes < 1:
        raise ValueError("max_strokes must be >= 1")
    if max_images < 0:
        raise ValueError("max_images must be >= 0")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if split not in manifest.get("images", {}):
        raise ValueError(f"split {split!r} not found in {manifest_path}")
    entries = list(manifest["images"][split])
    if data_root is None:
        data_root = Path(manifest.get("data_dir", "data/anime_images"))
    if not data_root.is_dir():
        raise ValueError(f"image data directory does not exist: {data_root}")
    verified = verify_manifest_hashes(entries, data_root)
    if max_images > 0 and len(entries) > max_images:
        entries = entries[:max_images]

    models = {}
    for name, path in model_specs:
        model, _payload = load_stroke_model(path, device=device)
        models[name] = model
    if not models and not include_baseline:
        raise ValueError("nothing to evaluate: enable baseline or pass --model")

    per_image: list[dict[str, Any]] = []
    method_rows: dict[str, list[dict[str, Any]]] = {}
    if include_baseline:
        method_rows["classical"] = []
    for name in models:
        method_rows[name] = []

    started = time.perf_counter()
    for done, entry in enumerate(entries, 1):
        raw = (data_root / entry["path"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as opened:
            image = preprocess_image(opened, max_side=max_side)
        rgb = np.asarray(image, dtype=np.uint8)
        line_map = extract_xdog_line_map(rgb)
        height, width = int(line_map.shape[0]), int(line_map.shape[1])
        target_mask = line_map >= 0.25
        image_record: dict[str, Any] = {
            "path": entry["path"],
            "show": entry.get("show", ""),
            "width": width,
            "height": height,
            "methods": {},
        }
        if include_baseline:
            baseline_start = time.perf_counter()
            baseline_doc = vectorize_classical_line_map(
                line_map,
                config=ClassicalBaselineConfig(
                    line_threshold=0.35,
                    tolerance_px=1.5,
                    max_strokes=max_strokes,
                ),
            )
            baseline_ms = (time.perf_counter() - baseline_start) * 1000.0
            baseline_record = _score_document(
                baseline_doc,
                height=height,
                width=width,
                target_mask=target_mask,
                runtime_ms=baseline_ms,
            )
            image_record["methods"]["classical"] = baseline_record
            method_rows["classical"].append(baseline_record)
        for name, model in models.items():
            model_start = time.perf_counter()
            result = vectorize_line_map(
                model,
                line_map,
                threshold=threshold,
                max_strokes=max_strokes,
                device=device,
            )
            model_ms = (time.perf_counter() - model_start) * 1000.0
            model_record = _score_document(
                result.document,
                height=height,
                width=width,
                target_mask=target_mask,
                runtime_ms=model_ms,
                candidate_strokes=result.candidate_strokes,
            )
            image_record["methods"][name] = model_record
            method_rows[name].append(model_record)
        per_image.append(image_record)
        if done % 10 == 0 or done == len(entries):
            print(f"{split}: {done}/{len(entries)} images evaluated", flush=True)

    summary = {method: summarize_records(rows) for method, rows in method_rows.items()}
    report = {
        "version": 1,
        "split": split,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "data_dir": str(data_root),
        "verified_hashes": verified,
        "evaluated_images": len(entries),
        "max_strokes": max_strokes,
        "threshold": threshold,
        "max_side": max_side,
        "device": device,
        "models": {name: str(path) for name, path in model_specs},
        "metadata": {
            "stroke_width": 1.6,
            "ink_threshold": 0.25,
            "target_mask_threshold": 0.25,
            "baseline_line_threshold": 0.35,
            "baseline_tolerance_px": 1.5,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
        "summary": summary,
        "images": per_image,
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"{'method':<12} {'images':>6} {'strokes':>8} {'F1@1':>7} "
        f"{'F1@2':>7} {'Chamfer':>8} {'ms':>9}",
        flush=True,
    )
    for method, summary in report["summary"].items():
        mean = summary["mean"]
        if not mean:
            print(f"{method:<12} {summary['images']:>6}", flush=True)
            continue
        print(
            f"{method:<12} {summary['images']:>6} {mean['stroke_count']:>8.1f} "
            f"{mean['f1_at_1px']:>7.4f} {mean['f1_at_2px']:>7.4f} "
            f"{mean['chamfer_distance_px']:>8.3f} {mean['runtime_ms']:>9.1f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/real_patches/anime_v1/manifest.json"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Image root (default: manifest data_dir).",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help=(
            "Model checkpoint to evaluate; repeatable. If omitted, existing "
            "checkpoints/synthetic/scaled/model.pt and "
            "checkpoints/real/anime_v1/model.pt are used when present."
        ),
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip the classical baseline.",
    )
    parser.add_argument("--max-strokes", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Evaluate only the first N images (0 = all; debug only).",
    )
    parser.add_argument("--out", type=Path, default=Path("out/eval/anime_v1.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest
    if not manifest_path.is_file():
        raise SystemExit(
            f"ERROR: manifest not found: {manifest_path}. "
            "Run scripts/prepare_anime_dataset.py first or pass --manifest."
        )
    try:
        model_specs = resolve_model_specs(args.model)
        report = evaluate_split(
            manifest_path=manifest_path,
            data_root=args.data_dir,
            split=args.split,
            model_specs=model_specs,
            include_baseline=not args.no_baseline,
            max_strokes=args.max_strokes,
            threshold=args.threshold,
            max_side=args.max_side,
            device=args.device,
            max_images=args.max_images,
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_summary(report)
    print(
        f"wrote {args.out} ({report['evaluated_images']} images, "
        f"{report['verified_hashes']} hashes verified)",
        flush=True,
    )


if __name__ == "__main__":
    main()
