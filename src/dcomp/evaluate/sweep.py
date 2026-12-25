"""Resumable grid sweep harness: pipeline -> render -> metrics -> JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from dcomp import __version__
from dcomp.config import RunConfig
from dcomp.emit import emit_document, render_viewer_html
from dcomp.evaluate.metrics import compute_metrics
from dcomp.ir.io import load_document
from dcomp.pipeline import run_pipeline
from dcomp.render.desmos_api import render_desmos
from dcomp.render.selfrender import save_self_render

_WORKER_API_KEY: str | None = None


@dataclass(frozen=True)
class SweepSpec:
    image: str
    colors: int = 12
    epsilon: float = 1.0
    tier: str = "polygon"
    vertices: int = 48
    seed: int = 0
    max_side: int = 640
    precision: int = 3
    fill_opacity: float = 1.0  # E5
    bleed_px: float = 0.0  # E5
    pl_top_layers: int = 4  # E7-lite
    trace_backend: str = "potrace"
    max_expressions: int = 5000  # E6
    max_vertices: int = 70000  # E6 + E3 corpus max
    renderer: str = "self"
    out_root: str = "out/sweep"

    def config_dict(self) -> dict[str, Any]:
        return {
            "colors": self.colors,
            "epsilon": self.epsilon,
            "tier": self.tier,
            "vertices": self.vertices,
            "seed": self.seed,
            "fill_opacity": self.fill_opacity,
            "bleed_px": self.bleed_px,
            "pl_top_layers": self.pl_top_layers,
            "trace_backend": self.trace_backend,
            "max_expressions": self.max_expressions,
            "max_vertices": self.max_vertices,
        }

    def cell(self) -> str:
        image_path = Path(self.image)
        try:
            image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        except OSError:
            image_sha = "missing"
        payload = {
            "image": str(image_path),
            "image_sha": image_sha,
            "config": self.config_dict(),
            "max_side": self.max_side,
            "precision": self.precision,
            "renderer": self.renderer,
            "code_version": __version__,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_run_config(self) -> RunConfig:
        return RunConfig(
            colors=self.colors,
            epsilon=self.epsilon,
            tier=self.tier,  # type: ignore[arg-type]
            vertices_per_region=self.vertices,
            seed=self.seed,
            max_side=self.max_side,
            precision=self.precision,
            fill_opacity=self.fill_opacity,
            bleed_px=self.bleed_px,
            pl_top_layers=self.pl_top_layers,
            trace_backend=self.trace_backend,  # type: ignore[arg-type]
            max_expressions=self.max_expressions,
            max_vertices=self.max_vertices,
            # M4.0: sweep harness currently sweeps the legacy fill baseline;
            # line mode is available through `dcomp run --output-mode line`.
            output_mode="fill",
        )


def _init_worker(api_key: str | None) -> None:
    global _WORKER_API_KEY
    _WORKER_API_KEY = api_key


def _elapsed(start: float) -> float:
    return round(time.perf_counter() - start, 3)


def run_cell(spec: SweepSpec, *, api_key: str | None = None) -> dict[str, Any]:
    """Execute one sweep cell and return a row ready for JSONL."""
    cell = spec.cell()
    out_dir = Path(spec.out_root) / cell[:16]
    config = spec.config_dict()
    started = time.perf_counter()
    try:
        run_pipeline(
            spec.image,
            out_dir,
            spec.to_run_config(),
            api_key=api_key or _WORKER_API_KEY,
        )
        doc = load_document(out_dir / "04-graph.json")
        reference = out_dir / "00-pre.png"
        artifacts: dict[str, str] = {
            "graph": str(out_dir / "04-graph.json"),
            "reference": str(reference),
        }
        render_started = time.perf_counter()
        if spec.renderer == "self":
            render_path = save_self_render(doc, out_dir / "render-self.png")
            artifacts["self"] = str(render_path)
        elif spec.renderer == "desmos":
            key = api_key or _WORKER_API_KEY or os.environ.get("DESMOS_API_KEY")
            tier = str(doc.metadata.config.get("tier", "polygon"))
            precision = int(doc.metadata.config.get("precision", 3))
            emit_result = emit_document(doc, tier=tier, precision=precision)
            html_text = render_viewer_html(
                doc, emit_result.expressions, api_key=key, screenshot=True
            )
            render_path = out_dir / "render-desmos.png"
            render_desmos(doc, html_text, render_path, api_key=key)
            artifacts["desmos"] = str(render_path)
        else:
            raise ValueError(f"unknown renderer: {spec.renderer!r}")
        frame_ms = round((time.perf_counter() - render_started) * 1000.0, 3)

        metrics = compute_metrics(reference, render_path).to_dict()
        metrics["frame_ms"] = frame_ms
        metrics["pan_latency_ms"] = None
        budget = doc.budget.model_dump()
        return {
            "cell": cell,
            "image": str(spec.image),
            "renderer": spec.renderer,
            "config": config,
            "artifacts": artifacts,
            "metrics": metrics,
            "budget": budget,
            "code_version": __version__,
            "duration_s": _elapsed(started),
            "status": "ok",
        }
    except Exception as exc:  # noqa: BLE001 - error rows are part of the contract
        return {
            "cell": cell,
            "image": str(spec.image),
            "renderer": spec.renderer,
            "config": config,
            "artifacts": {},
            "metrics": {},
            "budget": {},
            "code_version": __version__,
            "duration_s": _elapsed(started),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def existing_cells(path: str | Path) -> set[str]:
    target = Path(path)
    done: set[str] = set()
    if not target.exists():
        return done
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("cell"), str):
            done.add(row["cell"])
    return done


def load_sweep_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def run_sweep(
    specs: list[SweepSpec],
    out_path: str | Path,
    *,
    workers: int = 1,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Run all unfinished cells, appending each result to JSONL as it lands."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    done = existing_cells(target)
    pending: list[SweepSpec] = []
    seen: set[str] = set()
    for spec in specs:
        cell = spec.cell()
        if cell in done or cell in seen:
            continue
        seen.add(cell)
        pending.append(spec)
    if not pending:
        return []

    rows: list[dict[str, Any]] = []
    if workers <= 1 or len(pending) == 1:
        with target.open("a", encoding="utf-8") as handle:
            for spec in pending:
                row = run_cell(spec, api_key=api_key)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                rows.append(row)
        return rows

    max_workers = min(workers, len(pending))
    with (
        target.open("a", encoding="utf-8") as handle,
        ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(api_key,),
        ) as pool,
    ):
        futures = {pool.submit(run_cell, spec): spec for spec in pending}
        for future in as_completed(futures):
            row = future.result()
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            rows.append(row)
    return rows


def expand_sweep(
    images: list[str],
    *,
    colors: list[int],
    epsilons: list[float],
    tiers: list[str],
    vertices: list[int],
    seeds: list[int] | None = None,
    renderer: str = "self",
    out_root: str = "out/sweep",
    max_side: int = 640,
    precision: int = 3,
    fill_opacities: list[float] | None = None,
    bleeds: list[float] | None = None,
    pl_top_layers: list[int] | None = None,
    trace_backends: list[str] | None = None,
    max_expressions: int = 5000,
    max_vertices: int = 70000,
) -> list[SweepSpec]:
    specs: list[SweepSpec] = []
    for image in images:
        for color_count in colors:
            for epsilon in epsilons:
                for tier in tiers:
                    for vertex_count in vertices:
                        for seed in seeds or [0]:
                            for fill_opacity in fill_opacities or [1.0]:
                                for bleed_px in bleeds or [0.0]:
                                    for top_layers in pl_top_layers or [4]:
                                        for trace_backend in trace_backends or ["potrace"]:
                                            specs.append(
                                                SweepSpec(
                                                    image=image,
                                                    colors=color_count,
                                                    epsilon=epsilon,
                                                    tier=tier,
                                                    vertices=vertex_count,
                                                    seed=seed,
                                                    max_side=max_side,
                                                    precision=precision,
                                                    fill_opacity=fill_opacity,
                                                    bleed_px=bleed_px,
                                                    pl_top_layers=top_layers,
                                                    trace_backend=trace_backend,
                                                    max_expressions=max_expressions,
                                                    max_vertices=max_vertices,
                                                    renderer=renderer,
                                                    out_root=out_root,
                                                )
                                            )
    return specs


def load_grid(path: str | Path) -> dict[str, list[Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("grid YAML must be a mapping")
    allowed = {
        "colors",
        "epsilon",
        "tier",
        "vertices",
        "seed",
        "max_side",
        "precision",
        "fill_opacity",
        "bleed",
        "bleed_px",
        "pl_top_layers",
        "trace_backend",
        "max_expressions",
        "max_vertices",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown grid keys: {', '.join(unknown)}")
    return {key: list(value) if isinstance(value, list) else [value] for key, value in raw.items()}
