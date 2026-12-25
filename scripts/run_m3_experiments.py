#!/usr/bin/env python3
"""Run M3 tuning experiments E3-E7 on the pre-registered 10-image corpus.

E3-E5 and E7 use the resumable sweep harness with the self-render proxy
(E2 gate: Pearson r = 0.99247). E6 builds synthetic fixed-content documents to
ramp expression and vertex counts and measures self-render frame time (and
optionally real Desmos screenshot time).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from dcomp.emit import emit_document, render_viewer_html
from dcomp.evaluate.sweep import SweepSpec, expand_sweep, run_sweep
from dcomp.ir.model import Document
from dcomp.render.desmos_api import render_desmos
from dcomp.render.selfrender import render_self_array

CORPUS = sorted(str(p) for p in Path("assets/samples").glob("*.png"))
HIGH_CAPS = {"max_expressions": 1_000_000, "max_vertices": 1_000_000}


def _run_sweep_experiment(
    name: str,
    specs: list[SweepSpec],
    out_dir: Path,
    *,
    workers: int,
    api_key: str | None,
) -> None:
    target = out_dir / f"{name}.jsonl"
    rows = run_sweep(specs, target, workers=workers, api_key=api_key)
    errors = [row for row in rows if row.get("status") == "error"]
    print(f"{name}: ran {len(rows)} new cell(s), {len(errors)} error(s) -> {target}")
    for row in errors[:5]:
        print(f"  ERROR {Path(row['image']).name}: {row.get('error')}")


def run_e3(out_dir: Path, workers: int, api_key: str | None) -> None:
    specs = expand_sweep(
        CORPUS,
        colors=[2, 4, 6, 8, 10, 12, 14, 16, 20, 24],
        epsilons=[1.0],
        tiers=["polygon"],
        vertices=[48],
        renderer="self",
        out_root=str(out_dir / "cells"),
        **HIGH_CAPS,
    )
    _run_sweep_experiment("e3", specs, out_dir, workers=workers, api_key=api_key)


def run_e4(out_dir: Path, workers: int, api_key: str | None) -> None:
    specs = expand_sweep(
        CORPUS,
        colors=[12],
        epsilons=[0.3, 0.5, 1.0, 2.0, 4.0, 8.0],
        tiers=["curve"],
        vertices=[48],
        renderer="self",
        out_root=str(out_dir / "cells"),
        **HIGH_CAPS,
    )
    _run_sweep_experiment("e4", specs, out_dir, workers=workers, api_key=api_key)


def run_e5(out_dir: Path, workers: int, api_key: str | None) -> None:
    specs = expand_sweep(
        CORPUS,
        colors=[12],
        epsilons=[1.0],
        tiers=["polygon"],
        vertices=[48],
        fill_opacities=[0.7, 0.85, 0.9, 1.0],
        bleeds=[0.0, 0.25, 0.5],
        renderer="self",
        out_root=str(out_dir / "cells"),
        **HIGH_CAPS,
    )
    _run_sweep_experiment("e5", specs, out_dir, workers=workers, api_key=api_key)


def run_e7(out_dir: Path, workers: int, api_key: str | None) -> None:
    specs = expand_sweep(
        CORPUS,
        colors=[8, 12],
        epsilons=[0.5, 1.0, 2.0],
        tiers=["polygon", "pl", "curve"],
        vertices=[48],
        renderer="self",
        out_root=str(out_dir / "cells"),
        **HIGH_CAPS,
    )
    _run_sweep_experiment("e7", specs, out_dir, workers=workers, api_key=api_key)


def _synthetic_doc(n_polygons: int, vertices_per_polygon: int, size: int = 512) -> Document:
    """Fixed-content synthetic document: N regular polygons in a grid."""
    cols = max(1, int(math.ceil(math.sqrt(n_polygons))))
    rows = max(1, int(math.ceil(n_polygons / cols)))
    cell_w = size / cols
    cell_h = size / rows
    radius = max(1.0, min(cell_w, cell_h) * 0.38)
    units_per_px = 20.0 / size
    origin = size / 2.0
    rings = []
    for idx in range(n_polygons):
        cx_px = (idx % cols + 0.5) * cell_w
        cy_px = (idx // cols + 0.5) * cell_h
        cx = (cx_px - origin) * units_per_px
        cy = (origin - cy_px) * units_per_px
        r = radius * units_per_px
        verts = []
        for k in range(vertices_per_polygon):
            angle = 2.0 * math.pi * k / vertices_per_polygon
            verts.append([cx + r * math.cos(angle), cy + r * math.sin(angle)])
        segs = [
            {"kind": "line", "v0": k, "v1": (k + 1) % vertices_per_polygon}
            for k in range(vertices_per_polygon)
        ]
        area = 0.5 * vertices_per_polygon * r * r * math.sin(2.0 * math.pi / vertices_per_polygon)
        rings.append(
            {
                "id": f"r0001/{idx:04d}",
                "role": "outer",
                "parent": None,
                "closed": True,
                "area": area,
                "vertices": verts,
                "segments": segs,
                "sampled": None,
            }
        )
    rings.sort(key=lambda ring: (-ring["area"], ring["id"]))
    layer_area = sum(ring["area"] for ring in rings)
    data = {
        "ir_version": "1.0",
        "metadata": {
            "created_utc": "2026-12-25T00:00:00Z",
            "code_version": "0.1.0",
            "source": {
                "path": "synthetic",
                "sha256": "0" * 64,
                "width_px": size,
                "height_px": size,
            },
            "config": {"tier": "polygon", "precision": 3},
            "stage_timings_ms": {},
            "warnings": [],
        },
        "coordinate_system": {
            "type": "graph",
            "units_per_px": units_per_px,
            "origin_px": [origin, origin],
            "y_axis": "up",
            "view_bounds": {"left": -10.0, "right": 10.0, "bottom": -10.0, "top": 10.0},
        },
        "budget": {
            "expressions": 0,
            "vertices": 0,
            "curves": 0,
            "fills": 0,
            "estimated_state_bytes": 0,
        },
        "layers": [
            {
                "id": "r0001",
                "z": 0,
                "color": {"hex": "#2e3b45", "lab": [25.0, 0.0, -5.0], "name": None},
                "area": layer_area,
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "saliency": 1.0,
                "opacity": 1.0,
                "fill_opacity": 0.9,
                "rings": rings,
            }
        ],
    }
    return Document.model_validate(data)


def run_e6(
    out_dir: Path,
    *,
    api_key: str | None,
    desmos_points: bool = False,
) -> None:
    target = out_dir / "e6.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if target.exists():
        for line in target.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("key"), str):
                done.add(row["key"])
    expression_ramp = [50, 100, 200, 500, 1000, 2000, 5000]
    vertex_ramp = [24, 48, 96, 200, 400]
    with target.open("a", encoding="utf-8") as handle:
        for n_expr in expression_ramp:
            for v_count in vertex_ramp:
                key = f"e{n_expr}-v{v_count}"
                if key in done:
                    continue
                doc = _synthetic_doc(n_expr, v_count)
                emit_result = emit_document(doc, tier="polygon", precision=3)
                doc.budget = emit_result.budget
                started = time.perf_counter()
                for _ in range(3):
                    render_self_array(doc)
                self_ms = round((time.perf_counter() - started) * 1000.0 / 3.0, 3)
                row: dict[str, Any] = {
                    "key": key,
                    "experiment": "E6",
                    "expressions": n_expr,
                    "vertices_per_polygon": v_count,
                    "total_vertices": emit_result.budget.vertices,
                    "self_frame_ms": self_ms,
                    "desmos_screenshot_ms": None,
                    "status": "ok",
                }
                if (
                    desmos_points
                    and api_key
                    and n_expr in {50, 200, 500, 1000, 2000}
                    and v_count in {24, 96, 400}
                ):
                    try:
                        html_text = render_viewer_html(
                            doc, emit_result.expressions, api_key=api_key, screenshot=True
                        )
                        shot = out_dir / "e6-shots" / f"{key}.png"
                        elapsed = render_desmos(
                            doc, html_text, shot, api_key=api_key, timeout_ms=60_000
                        )
                        row["desmos_screenshot_ms"] = elapsed
                        row["artifacts"] = {"desmos": str(shot)}
                    except Exception as exc:  # noqa: BLE001
                        row["status"] = "desmos_error"
                        row["error"] = f"{type(exc).__name__}: {exc}"
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                print(
                    f"E6 {key}: expr={n_expr} v={v_count} self_ms={self_ms} "
                    f"desmos_ms={row['desmos_screenshot_ms']}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment", choices=["e3", "e4", "e5", "e6", "e7", "all"], default="all"
    )
    parser.add_argument("--out-dir", default="results/m3")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--e6-desmos", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["e3", "e4", "e5", "e6", "e7"] if args.experiment == "all" else [args.experiment]
    for name in names:
        if name == "e3":
            run_e3(out_dir, args.workers, args.api_key)
        elif name == "e4":
            run_e4(out_dir, args.workers, args.api_key)
        elif name == "e5":
            run_e5(out_dir, args.workers, args.api_key)
        elif name == "e6":
            run_e6(out_dir, api_key=args.api_key, desmos_points=args.e6_desmos)
        elif name == "e7":
            run_e7(out_dir, args.workers, args.api_key)


if __name__ == "__main__":
    main()
