#!/usr/bin/env python3
"""Validation diagnostics: oracle patch-label ceiling + error-vs-stroke sweep.

For each image in the selected split (validation by default):
- extract XDoG line map (same as demo/evaluation),
- fit the uncapped classical baseline as the reference curve set,
- build the *oracle* candidate curves by running the exact patch label
  extraction used by prepare_anime_dataset.py, then merging those ground-truth
  patch strokes through the same merge step used by model inference,
- run every model checkpoint once to get its uncapped merged curve list,
- score prefixes of each curve list at several stroke caps.

The oracle row is the ceiling of the current 64x64 patch + merge representation:
no learned model can beat it after the same merge/cap pipeline.

Example:
  .venv/bin/python scripts/diagnose_anime.py --split val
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
from dcomp.fit.classical import ClassicalBaselineConfig, vectorize_classical_line_map
from dcomp.ir.strokes import (
    StrokeDocument,
    clips_to_image,
    normalized_to_image_points,
)
from dcomp.ml.data.patches import PATCH_SIZE, PATCH_STRIDE, tile_origins
from dcomp.ml.data.real_patches import extract_patch_strokes
from dcomp.ml.hybrid import HybridConfig, vectorize_hybrid_line_map
from dcomp.ml.inference import load_stroke_model, vectorize_line_map
from dcomp.ml.merge import PatchStroke, merge_patch_strokes
from dcomp.ml.refine import RefinementConfig
from dcomp.preprocess.resize import preprocess_image
from dcomp.render.strokes import rasterize_stroke_document
from dcomp.trace.xdog import extract_xdog_line_map

DEFAULT_MODEL_CANDIDATES = (
    ("synthetic", Path("checkpoints/synthetic/scaled/model.pt")),
    ("anime_v1", Path("checkpoints/real/anime_v1/model.pt")),
    ("anime_v2", Path("checkpoints/real/anime_v2/model.pt")),
)
DEFAULT_CAPS = "25,50,75,100,150,200,300"
SUMMARY_KEYS = (
    "stroke_count",
    "f1_at_1px",
    "f1_at_2px",
    "precision_at_2px",
    "recall_at_2px",
    "chamfer_distance_px",
    "pipeline_ms",
    "render_ms",
)


def parse_caps(raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("caps must contain at least one integer")
    try:
        caps = sorted({int(part) for part in parts})
    except ValueError as exc:
        raise ValueError(f"invalid caps list: {raw!r}") from exc
    if any(cap < 1 for cap in caps):
        raise ValueError("all caps must be >= 1")
    return caps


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


def merged_to_document(
    merged: list[PatchStroke],
    *,
    width: int,
    height: int,
) -> StrokeDocument:
    strokes = []
    for stroke in merged:
        pts = clips_to_image(
            np.asarray(stroke.points, dtype=np.float64),
            image_width=width,
            image_height=height,
        )
        strokes.append([[float(point[0]), float(point[1])] for point in pts])
    return StrokeDocument.from_strokes(strokes, image_width=width, image_height=height)


def slice_document(document: StrokeDocument, cap: int) -> StrokeDocument:
    if cap >= len(document.strokes):
        return document
    return StrokeDocument(
        image_width=document.image_width,
        image_height=document.image_height,
        strokes=[stroke.model_copy(deep=True) for stroke in document.strokes[:cap]],
    )


def oracle_patch_candidates(
    full_document: StrokeDocument,
    *,
    width: int,
    height: int,
    patch_size: int = PATCH_SIZE,
    stride: int = PATCH_STRIDE,
) -> tuple[list[PatchStroke], int]:
    origins_x = tile_origins(width, patch_size=patch_size, stride=stride)
    origins_y = tile_origins(height, patch_size=patch_size, stride=stride)
    candidates: list[PatchStroke] = []
    patch_count = 0
    for origin_y in origins_y:
        for origin_x in origins_x:
            patch_count += 1
            patch_strokes, valid = extract_patch_strokes(
                full_document,
                origin_x,
                origin_y,
                patch_size=patch_size,
            )
            for points in patch_strokes[valid]:
                global_points = normalized_to_image_points(
                    points,
                    patch_origin=(origin_x, origin_y),
                    patch_size=patch_size,
                )
                candidates.append(
                    PatchStroke(
                        points=global_points,
                        existence=1.0,
                        origin=(origin_x, origin_y),
                    )
                )
    return candidates, patch_count


def score_cap(
    document: StrokeDocument,
    *,
    cap: int,
    width: int,
    height: int,
    target_mask: np.ndarray,
    pipeline_ms: float,
) -> dict[str, Any]:
    selected = slice_document(document, cap)
    render_start = time.perf_counter()
    coverage = rasterize_stroke_document(
        selected,
        height=height,
        width=width,
        stroke_width=1.6,
    )
    render_ms = (time.perf_counter() - render_start) * 1000.0
    score = score_rendered_mask(
        coverage >= 0.25,
        target_mask,
        stroke_count=len(selected.strokes),
        render_ms=render_ms,
    )
    return {
        "stroke_count": int(len(selected.strokes)),
        "f1_at_1px": float(score.f1_at_1px),
        "f1_at_2px": float(score.f1_at_2px),
        "precision_at_2px": float(score.precision_at_2px),
        "recall_at_2px": float(score.recall_at_2px),
        "chamfer_distance_px": float(score.chamfer_distance_px),
        "pipeline_ms": float(pipeline_ms),
        "render_ms": float(render_ms),
    }


def _score_document_by_cap(
    document: StrokeDocument,
    *,
    caps: list[int],
    width: int,
    height: int,
    target_mask: np.ndarray,
    pipeline_ms: float,
) -> dict[str, dict[str, Any]]:
    return {
        str(cap): score_cap(
            document,
            cap=cap,
            width=width,
            height=height,
            target_mask=target_mask,
            pipeline_ms=pipeline_ms,
        )
        for cap in caps
    }


def run_diagnostics(
    *,
    manifest_path: Path,
    data_root: Path | None,
    split: str,
    caps: list[int],
    model_specs: list[tuple[str, Path]],
    threshold: float,
    max_side: int,
    device: str,
    max_images: int = 0,
    include_oracle: bool = True,
    refine_config: RefinementConfig | None = None,
    hybrid_config: HybridConfig | None = None,
) -> dict[str, Any]:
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
    if not models and not include_oracle:
        raise ValueError("nothing to evaluate: enable oracle or pass --model")

    method_names = ["classical"]
    if include_oracle:
        method_names.append("oracle_labels")
    if hybrid_config is not None:
        method_names.append("hybrid")
    method_names.extend(models.keys())
    rows_by_method: dict[str, dict[str, list[dict[str, Any]]]] = {
        method: {str(cap): [] for cap in caps} for method in method_names
    }

    per_image: list[dict[str, Any]] = []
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

        classical_start = time.perf_counter()
        classical_full = vectorize_classical_line_map(
            line_map,
            config=ClassicalBaselineConfig(
                line_threshold=0.35,
                tolerance_px=1.5,
                max_strokes=None,
            ),
        )
        classical_ms = (time.perf_counter() - classical_start) * 1000.0
        image_record["methods"]["classical"] = _score_document_by_cap(
            classical_full,
            caps=caps,
            width=width,
            height=height,
            target_mask=target_mask,
            pipeline_ms=classical_ms,
        )

        if include_oracle:
            oracle_start = time.perf_counter()
            candidates, patch_count = oracle_patch_candidates(
                classical_full,
                width=width,
                height=height,
            )
            oracle_merged = merge_patch_strokes(candidates, max_strokes=None)
            oracle_ms = (time.perf_counter() - oracle_start) * 1000.0
            oracle_doc = merged_to_document(oracle_merged, width=width, height=height)
            oracle_scores = _score_document_by_cap(
                oracle_doc,
                caps=caps,
                width=width,
                height=height,
                target_mask=target_mask,
                pipeline_ms=oracle_ms,
            )
            for cap_record in oracle_scores.values():
                cap_record["candidate_strokes"] = len(candidates)
                cap_record["patch_count"] = patch_count
            image_record["methods"]["oracle_labels"] = oracle_scores

        if hybrid_config is not None:
            hybrid_start = time.perf_counter()
            hybrid_doc = vectorize_hybrid_line_map(
                line_map,
                config=HybridConfig(
                    line_threshold=hybrid_config.line_threshold,
                    tolerance_px=hybrid_config.tolerance_px,
                    target_threshold=hybrid_config.target_threshold,
                    raster_thickness=hybrid_config.raster_thickness,
                    samples=hybrid_config.samples,
                    max_strokes=None,
                    device=device,
                ),
            )
            hybrid_ms = (time.perf_counter() - hybrid_start) * 1000.0
            hybrid_scores = _score_document_by_cap(
                hybrid_doc,
                caps=caps,
                width=width,
                height=height,
                target_mask=target_mask,
                pipeline_ms=hybrid_ms,
            )
            image_record["methods"]["hybrid"] = hybrid_scores

        for name, model in models.items():
            model_start = time.perf_counter()
            result = vectorize_line_map(
                model,
                line_map,
                threshold=threshold,
                max_strokes=None,
                device=device,
                refine_config=refine_config,
            )
            model_ms = (time.perf_counter() - model_start) * 1000.0
            model_scores = _score_document_by_cap(
                result.document,
                caps=caps,
                width=width,
                height=height,
                target_mask=target_mask,
                pipeline_ms=model_ms,
            )
            for cap_record in model_scores.values():
                cap_record["candidate_strokes"] = result.candidate_strokes
                cap_record["patch_count"] = result.patch_count
            image_record["methods"][name] = model_scores

        for method in method_names:
            method_record = image_record["methods"].get(method)
            if method_record is None:
                continue
            for cap in caps:
                rows_by_method[method][str(cap)].append(method_record[str(cap)])
        per_image.append(image_record)
        if done % 10 == 0 or done == len(entries):
            print(f"{split}: {done}/{len(entries)} images diagnosed", flush=True)

    summary = {
        method: {str(cap): summarize_records(rows_by_method[method][str(cap)]) for cap in caps}
        for method in method_names
    }
    report = {
        "version": 1,
        "split": split,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "data_dir": str(data_root),
        "verified_hashes": verified,
        "evaluated_images": len(entries),
        "caps": caps,
        "threshold": threshold,
        "max_side": max_side,
        "device": device,
        "models": {name: str(path) for name, path in model_specs},
        "include_oracle": include_oracle,
        "metadata": {
            "stroke_width": 1.6,
            "ink_threshold": 0.25,
            "target_mask_threshold": 0.25,
            "baseline_line_threshold": 0.35,
            "baseline_tolerance_px": 1.5,
            "patch_size": PATCH_SIZE,
            "patch_stride": PATCH_STRIDE,
            "refine": refine_config.to_dict() if refine_config is not None else None,
            "hybrid": hybrid_config.to_dict() if hybrid_config is not None else None,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
        "summary": summary,
        "images": per_image,
    }
    return report


def print_summary(report: dict[str, Any]) -> None:
    print(
        f"{'method':<14} {'cap':>5} {'images':>6} {'strokes':>8} "
        f"{'F1@1':>7} {'F1@2':>7} {'Prec@2':>7} {'Rec@2':>7} "
        f"{'Chamfer':>8} {'pipe ms':>8}",
        flush=True,
    )
    for method, by_cap in report["summary"].items():
        for cap in report["caps"]:
            summary = by_cap[str(cap)]
            mean = summary["mean"]
            if not mean:
                print(f"{method:<14} {cap:>5} {summary['images']:>6}", flush=True)
                continue
            print(
                f"{method:<14} {cap:>5} {summary['images']:>6} "
                f"{mean['stroke_count']:>8.1f} {mean['f1_at_1px']:>7.4f} "
                f"{mean['f1_at_2px']:>7.4f} {mean['precision_at_2px']:>7.4f} "
                f"{mean['recall_at_2px']:>7.4f} "
                f"{mean['chamfer_distance_px']:>8.3f} "
                f"{mean['pipeline_ms']:>8.1f}",
                flush=True,
            )


def write_plot(report: dict[str, Any], path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot", flush=True)
        return None
    caps = report["caps"]
    methods = list(report["summary"].keys())
    metrics = [
        ("f1_at_2px", "F1 @ 2 px (higher better)"),
        ("chamfer_distance_px", "Chamfer distance px (lower better)"),
        ("precision_at_2px", "Precision @ 2 px"),
        ("recall_at_2px", "Recall @ 2 px"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for method in methods:
            xs = [report["summary"][method][str(cap)]["mean"]["stroke_count"] for cap in caps]
            ys = [report["summary"][method][str(cap)]["mean"][metric] for cap in caps]
            ax.plot(xs, ys, marker="o", label=method)
        ax.set_title(title)
        ax.set_xlabel("Mean curves per image (after cap)")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Anime {report['split']} diagnostics: error vs curve count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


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
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--caps",
        default=DEFAULT_CAPS,
        help=f"Comma-separated curve caps (default: {DEFAULT_CAPS}).",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help=(
            "Model checkpoint to diagnose; repeatable. If omitted, existing "
            "synthetic/anime_v1/anime_v2 checkpoints are used."
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Diagnose only the first N images (0 = all; debug only).",
    )
    parser.add_argument(
        "--no-oracle",
        action="store_true",
        help="Skip the ground-truth patch-label oracle ceiling.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/eval/diagnostics_val.json"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("out/eval/diagnostics_val.png"),
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Apply post-prediction cubic refinement against the XDoG line map.",
    )
    parser.add_argument("--refine-steps", type=int, default=24)
    parser.add_argument("--refine-lr", type=float, default=0.5)
    parser.add_argument("--refine-window", type=int, default=96)
    parser.add_argument("--refine-band-px", type=float, default=8.0)
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Add hybrid classical candidates + greedy coverage pruning.",
    )
    parser.add_argument("--hybrid-tolerance", type=float, default=1.5)
    parser.add_argument("--hybrid-thickness", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise SystemExit(
            f"ERROR: manifest not found: {args.manifest}. "
            "Run scripts/prepare_anime_dataset.py first or pass --manifest."
        )
    try:
        caps = parse_caps(args.caps)
        model_specs = resolve_model_specs(args.model)
        report = run_diagnostics(
            manifest_path=args.manifest,
            data_root=args.data_dir,
            split=args.split,
            caps=caps,
            model_specs=model_specs,
            threshold=args.threshold,
            max_side=args.max_side,
            device=args.device,
            max_images=args.max_images,
            include_oracle=not args.no_oracle,
            refine_config=(
                RefinementConfig(
                    steps=args.refine_steps,
                    lr_px=args.refine_lr,
                    window_size=args.refine_window,
                    band_px=args.refine_band_px,
                )
                if args.refine
                else None
            ),
            hybrid_config=(
                HybridConfig(
                    tolerance_px=args.hybrid_tolerance,
                    raster_thickness=args.hybrid_thickness,
                )
                if args.hybrid
                else None
            ),
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print_summary(report)
    plot_path = write_plot(report, args.plot)
    print(
        f"wrote {args.out} ({report['evaluated_images']} images, "
        f"{report['verified_hashes']} hashes verified)",
        flush=True,
    )
    if plot_path is not None:
        print(f"wrote {plot_path}", flush=True)


if __name__ == "__main__":
    main()
