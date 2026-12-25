"""dcomp command-line interface (wiring only; algorithms live in stages)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from PIL import Image
from pydantic import ValidationError

from dcomp import __version__
from dcomp.config import resolve_config
from dcomp.emit import emit_document, plot_stroke_document, render_viewer_html
from dcomp.env import load_dotenv
from dcomp.evaluate.experiments import e2_from_files, run_e1
from dcomp.evaluate.line_metrics import compute_line_metrics
from dcomp.evaluate.metrics import compute_metrics
from dcomp.evaluate.report import generate_report
from dcomp.evaluate.stroke_metrics import score_stroke_file
from dcomp.evaluate.sweep import (
    expand_sweep,
    load_grid,
    load_sweep_rows,
    run_sweep,
)
from dcomp.ir import load_document
from dcomp.ir.strokes import load_strokes, save_strokes
from dcomp.pipeline import overlay_data_uri, run_pipeline
from dcomp.render import render_desmos, save_self_render
from dcomp.studio import serve as serve_studio

app = typer.Typer(
    name="dcomp",
    help="Desmos Compiler: turn a raster image into a Desmos graph.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"dcomp {__version__}")
        raise typer.Exit()


@app.callback()
def root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the dcomp version and exit.",
    ),
) -> None:
    """Desmos Compiler command line."""


@app.command("validate")
def validate_cmd(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to an IR v1.0 graph JSON document.",
        ),
    ],
) -> None:
    """Validate an IR document against the v1.0 contract."""
    try:
        doc = load_document(path)
    except (ValidationError, ValueError, OSError) as exc:
        typer.echo(f"INVALID {path}: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    curves = sum(
        1
        for layer in doc.layers
        for ring in layer.rings
        for seg in ring.segments
        if seg.kind == "cubic"
    )
    typer.echo(
        f"OK {path}: ir_version={doc.ir_version} layers={len(doc.layers)} "
        f"vertices={doc.budget.vertices} cubics={curves}"
    )


@app.command("run")
def run_cmd(
    image: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Input image."),
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("out"),
    colors: int | None = typer.Option(None, "--colors", min=2, help="Number of palette colors."),
    epsilon: float | None = typer.Option(
        None, "--epsilon", min=0.01, help="Fit tolerance in pixels."
    ),
    output_mode: str | None = typer.Option(
        None, "--output-mode", help="Pipeline mode: line | fill (default from config)."
    ),
    line_threshold: int | None = typer.Option(
        None, "--line-threshold", min=0, max=255, help="Line mode dark cutoff (0 = auto)."
    ),
    stroke_width: float | None = typer.Option(
        None, "--stroke-width", min=0.1, max=20.0, help="Line-art self-render stroke width."
    ),
    tier: str | None = typer.Option(
        None, "--tier", help="Fill emitter tier: polygon | pl | curve."
    ),
    vertices: int | None = typer.Option(None, "--vertices", min=3, help="Max vertices per region."),
    precision: int | None = typer.Option(
        None, "--precision", min=0, help="Decimals in emitted LaTeX."
    ),
    seed: int | None = typer.Option(None, "--seed", help="k-means RNG seed."),
    trace_backend: str | None = typer.Option(
        None, "--backend", help="Trace backend: potrace | contour."
    ),
    fill_opacity: float | None = typer.Option(
        None, "--fill-opacity", min=0.0, max=1.0, help="Polygon fill opacity."
    ),
    bleed: float | None = typer.Option(
        None, "--bleed", min=0.0, help="Outward fill bleed in pixels (seam mitigation)."
    ),
    pl_top_layers: int | None = typer.Option(
        None, "--pl-top-layers", min=1, help="Tier PL: number of top saliency layers to curve."
    ),
    max_side: int | None = typer.Option(
        None, "--max-side", min=8, help="Max preprocessed image side."
    ),
    config: Annotated[
        Path | None,
        typer.Option("--config", exists=True, dir_okay=False, help="YAML config file."),
    ] = None,
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key for viewer.html (or DESMOS_API_KEY)."
    ),
    overlay: Annotated[
        Path | None,
        typer.Option("--overlay", exists=True, dir_okay=False, help="Overlay image in viewer."),
    ] = None,
) -> None:
    """Run the full M1 pipeline on an image and write artifacts to --out."""
    overrides = {
        "output_mode": output_mode,
        "line_threshold": line_threshold,
        "stroke_width": stroke_width,
        "colors": colors,
        "epsilon": epsilon,
        "tier": tier,
        "vertices_per_region": vertices,
        "precision": precision,
        "seed": seed,
        "trace_backend": trace_backend,
        "fill_opacity": fill_opacity,
        "bleed_px": bleed,
        "pl_top_layers": pl_top_layers,
        "max_side": max_side,
    }
    try:
        cfg = resolve_config(config_path=config, overrides=overrides)
        result = run_pipeline(
            image,
            out,
            cfg,
            api_key=api_key,
            overlay_image=overlay,
        )
    except (ValueError, NotImplementedError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    doc = result.document
    total_ms = sum(result.timings_ms.values())
    typer.echo(f"wrote {result.out_dir}/ (00-pre.png .. viewer.html)")
    typer.echo(
        f"mode={doc.metadata.config.get('output_mode', 'fill')} "
        f"tier={doc.metadata.config.get('tier', 'polygon')} "
        f"layers={len(doc.layers)} expressions={doc.budget.expressions} "
        f"vertices={doc.budget.vertices} size={doc.metadata.source.width_px}x"
        f"{doc.metadata.source.height_px} total_ms={total_ms:.1f}"
    )
    if result.warnings:
        typer.echo(f"warnings={len(result.warnings)} (see 04-graph.json metadata.warnings)")


@app.command("view")
def view_cmd(
    graph: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="IR graph JSON."),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output HTML (default: next to graph)."),
    ] = None,
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key to inline (or DESMOS_API_KEY)."
    ),
    overlay: Annotated[
        Path | None,
        typer.Option("--overlay", exists=True, dir_okay=False, help="Overlay image in viewer."),
    ] = None,
    precision: int = typer.Option(3, "--precision", min=0, help="Decimals in emitted LaTeX."),
) -> None:
    """Generate viewer.html from an existing IR graph JSON."""
    try:
        doc = load_document(graph)
        tier = str(doc.metadata.config.get("tier", "polygon"))
        result = emit_document(doc, tier=tier, precision=precision)
        key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
        overlay_uri = overlay_data_uri(overlay) if overlay is not None else None
        html_text = render_viewer_html(
            doc, result.expressions, api_key=key, overlay_data_uri=overlay_uri
        )
    except (ValidationError, ValueError, NotImplementedError, OSError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    target = out if out is not None else graph.parent / "viewer.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    typer.echo(f"wrote {target} ({len(result.expressions)} expressions)")


def _split_csv(raw: str, cast, name: str) -> list:
    try:
        values = [cast(part.strip()) for part in str(raw).split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"invalid {name}: {raw!r}") from exc
    if not values:
        raise ValueError(f"{name} must not be empty")
    return values


@app.command("score-strokes")
def score_strokes_cmd(
    strokes: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Stroke JSON file."),
    ],
    target: Annotated[
        Path,
        typer.Option(
            "--target", exists=True, dir_okay=False, readable=True, help="Target line image."
        ),
    ],
    stroke_width: float = typer.Option(1.5, "--stroke-width", min=0.1),
    ink_threshold: float = typer.Option(0.25, "--ink-threshold", min=0.0, max=1.0),
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Optional JSON output path.")
    ] = None,
) -> None:
    """Score a stroke JSON file against a target image using the canonical rasterizer."""
    try:
        score = score_stroke_file(
            strokes, target, stroke_width=stroke_width, ink_threshold=ink_threshold
        )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    text = json.dumps(score.to_dict(), indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command("classical")
def classical_cmd(
    image: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Input image."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output stroke JSON path."),
    ] = Path("out/classical/strokes.json"),
    threshold: float = typer.Option(
        0.35, "--threshold", min=0.0, max=1.0, help="XDoG threshold before skeletonizing."
    ),
    tolerance: float = typer.Option(
        1.5, "--tolerance", min=0.05, help="Max cubic fit deviation in pixels."
    ),
    max_strokes: int = typer.Option(200, "--max-strokes", min=1, help="Longest-stroke cap."),
    max_side: int = typer.Option(512, "--max-side", min=16, max=4096, help="Max image side."),
    stroke_width: float = typer.Option(
        1.6, "--stroke-width", min=0.1, help="Raster width used for score diagnostics."
    ),
) -> None:
    """Classical baseline: XDoG -> threshold -> skeletonize -> fit cubics."""
    from dcomp.evaluate.stroke_metrics import score_rendered_mask
    from dcomp.fit.classical import ClassicalBaselineConfig, vectorize_classical_image
    from dcomp.preprocess.resize import preprocess_image
    from dcomp.render.strokes import rasterize_stroke_document
    from dcomp.trace.xdog import extract_xdog_line_map

    try:
        with Image.open(image) as opened:
            rgb_image = preprocess_image(opened, max_side=max_side)
        rgb = np.asarray(rgb_image, dtype=np.uint8)
        config = ClassicalBaselineConfig(
            line_threshold=threshold,
            tolerance_px=tolerance,
            max_strokes=max_strokes,
        )
        started = time.perf_counter()
        doc = vectorize_classical_image(rgb, config=config)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        save_strokes(doc, out)
        line_map = extract_xdog_line_map(rgb)
        coverage = rasterize_stroke_document(
            doc,
            height=doc.image_height,
            width=doc.image_width,
            stroke_width=stroke_width,
        )
        score = score_rendered_mask(
            coverage >= 0.25,
            line_map >= 0.25,
            stroke_count=len(doc.strokes),
            render_ms=elapsed_ms,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(f"wrote {out} ({len(doc.strokes)} strokes in {elapsed_ms:.0f} ms)")
    typer.echo(
        json.dumps(
            {
                "chamfer_distance_px": round(score.chamfer_distance_px, 3),
                "f1_at_2px": round(score.f1_at_2px, 4),
                "image_height": doc.image_height,
                "image_width": doc.image_width,
                "max_strokes": max_strokes,
                "stroke_count": len(doc.strokes),
                "threshold": threshold,
                "tolerance_px": tolerance,
            },
            indent=2,
            sort_keys=True,
        )
    )


@app.command("plot-strokes")
def plot_strokes_cmd(
    strokes: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Stroke JSON file."),
    ],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Output directory for graph.txt + viewer.html.")
    ] = Path("out/stroke-demo"),
    precision: int = typer.Option(3, "--precision", min=0, max=8),
    line_width: float = typer.Option(1.5, "--line-width", min=0.1),
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key for viewer.html (or DESMOS_API_KEY)."
    ),
    overlay: Annotated[
        Path | None,
        typer.Option("--overlay", exists=True, dir_okay=False, help="Optional image to overlay."),
    ] = None,
) -> None:
    """Emit graph.txt and viewer.html from a stroke JSON file (y flip handled)."""
    key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
    try:
        doc = load_strokes(strokes)
        result = plot_stroke_document(
            doc,
            out,
            precision=precision,
            line_width=line_width,
            api_key=key,
            overlay_path=overlay,
        )
    except (ValidationError, ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        f"plotted {len(result.emit_result.expressions)} stroke(s) -> "
        f"{result.graph_text}, {result.viewer_html}"
    )


@app.command("render")
def render_cmd(
    graph: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="IR graph JSON."),
    ],
    renderer: str = typer.Option("self", "--renderer", help="Renderer: self | desmos."),
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output PNG (default: next to graph)."),
    ] = None,
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key (or DESMOS_API_KEY)."
    ),
    timeout_ms: int = typer.Option(
        30_000, "--timeout-ms", min=1000, help="Desmos wait timeout in ms."
    ),
) -> None:
    """Render an IR document to PNG with the self or Desmos renderer."""
    try:
        doc = load_document(graph)
        target = out if out is not None else graph.parent / f"render-{renderer}.png"
        if renderer == "self":
            written = save_self_render(doc, target)
            elapsed = None
        elif renderer == "desmos":
            key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
            tier = str(doc.metadata.config.get("tier", "polygon"))
            precision = int(doc.metadata.config.get("precision", 3))
            emit_result = emit_document(doc, tier=tier, precision=precision)
            html_text = render_viewer_html(
                doc, emit_result.expressions, api_key=key, screenshot=True
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            elapsed = render_desmos(doc, html_text, target, api_key=key, timeout_ms=timeout_ms)
            written = target
        else:
            raise ValueError(f"unknown renderer: {renderer!r}")
    except (ValidationError, ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if elapsed is None:
        typer.echo(f"wrote {written} (self render)")
    else:
        typer.echo(f"wrote {written} (desmos screenshot in {elapsed:.1f} ms)")


@app.command("eval")
def eval_cmd(
    render: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Rendered PNG."),
    ],
    reference: Annotated[
        Path,
        typer.Option("--reference", exists=True, dir_okay=False, help="Reference PNG."),
    ],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Optional metrics JSON path."),
    ] = None,
    mode: str = typer.Option("fill", "--mode", help="Metric set: fill | line."),
) -> None:
    """Compute fidelity metrics between a render and the reference image."""
    try:
        if mode == "line":
            metrics = compute_line_metrics(reference, render).to_dict()
        elif mode == "fill":
            metrics = compute_metrics(reference, render).to_dict()
        else:
            raise ValueError(f"unknown metric mode: {mode!r} (use fill or line)")
    except (ValueError, OSError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(json.dumps(metrics, indent=2, sort_keys=True))


@app.command("sweep")
def sweep_cmd(
    images: Annotated[
        list[Path],
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Images to sweep."),
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Resumable JSONL results file.")] = Path(
        "results/sweep.jsonl"
    ),
    colors: str = typer.Option("12", "--colors", help="Comma list of color counts."),
    epsilon: str = typer.Option("1.0", "--epsilon", help="Comma list of epsilon values."),
    tier: str = typer.Option("polygon", "--tier", help="Comma list of tiers."),
    vertices: str = typer.Option("48", "--vertices", help="Comma list of vertex caps."),
    fill_opacity: str = typer.Option("1.0", "--fill-opacity", help="Comma list of fill opacities."),
    bleed: str = typer.Option("0.0", "--bleed", help="Comma list of bleed pixels."),
    pl_top_layers: str = typer.Option(
        "4", "--pl-top-layers", help="Comma list of PL top-layer counts."
    ),
    max_expressions: int = typer.Option(
        5000, "--max-expressions", min=1, help="Hard expression cap."
    ),
    max_vertices: int = typer.Option(70000, "--max-vertices", min=3, help="Hard vertex cap."),
    seeds: str = typer.Option("0", "--seeds", help="Comma list of seeds."),
    renderer: str = typer.Option("self", "--renderer", help="Renderer: self | desmos."),
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Per-cell artifact root.")] = Path(
        "out/sweep"
    ),
    workers: int = typer.Option(
        1, "--workers", min=1, help="Process pool size (Desmos: cap at 4)."
    ),
    grid: Annotated[
        Path | None,
        typer.Option("--grid", exists=True, dir_okay=False, help="YAML sweep grid."),
    ] = None,
    max_side: int = typer.Option(640, "--max-side", min=8, help="Preprocess max side."),
    precision: int = typer.Option(3, "--precision", min=0, help="Emitted LaTeX precision."),
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key (or DESMOS_API_KEY)."
    ),
) -> None:
    """Run a resumable configuration sweep and append rows to JSONL."""
    try:
        if grid is not None:
            grid_values = load_grid(grid)
            color_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("colors", ["12"])), int, "colors"
            )
            epsilon_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("epsilon", ["1.0"])),
                float,
                "epsilon",
            )
            tier_values = [str(v) for v in grid_values.get("tier", ["polygon"])]
            vertices_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("vertices", ["48"])),
                int,
                "vertices",
            )
            seed_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("seeds", grid_values.get("seed", ["0"]))),
                int,
                "seeds",
            )
            fill_opacity_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("fill_opacity", ["1.0"])),
                float,
                "fill_opacity",
            )
            bleed_raw = grid_values.get("bleed", grid_values.get("bleed_px", ["0.0"]))
            bleed_values = _split_csv(",".join(str(v) for v in bleed_raw), float, "bleed")
            top_layer_values = _split_csv(
                ",".join(str(v) for v in grid_values.get("pl_top_layers", ["4"])),
                int,
                "pl_top_layers",
            )
            backend_values = [str(v) for v in grid_values.get("trace_backend", ["potrace"])]
            grid_max_expressions = int(grid_values.get("max_expressions", [max_expressions])[0])
            grid_max_vertices = int(grid_values.get("max_vertices", [max_vertices])[0])
            grid_max_side = int(grid_values.get("max_side", [max_side])[0])
            grid_precision = int(grid_values.get("precision", [precision])[0])
        else:
            color_values = _split_csv(colors, int, "colors")
            epsilon_values = _split_csv(epsilon, float, "epsilon")
            tier_values = _split_csv(tier, str, "tier")
            vertices_values = _split_csv(vertices, int, "vertices")
            seed_values = _split_csv(seeds, int, "seeds")
            fill_opacity_values = _split_csv(fill_opacity, float, "fill_opacity")
            bleed_values = _split_csv(bleed, float, "bleed")
            top_layer_values = _split_csv(pl_top_layers, int, "pl_top_layers")
            backend_values = ["potrace"]
            grid_max_expressions = max_expressions
            grid_max_vertices = max_vertices
            grid_max_side = max_side
            grid_precision = precision
        if renderer == "desmos" and workers > 4:
            workers = 4
        specs = expand_sweep(
            [str(image) for image in images],
            colors=color_values,
            epsilons=epsilon_values,
            tiers=tier_values,
            vertices=vertices_values,
            seeds=seed_values,
            renderer=renderer,
            out_root=str(out_dir),
            max_side=grid_max_side,
            precision=grid_precision,
            fill_opacities=fill_opacity_values,
            bleeds=bleed_values,
            pl_top_layers=top_layer_values,
            trace_backends=backend_values,
            max_expressions=grid_max_expressions,
            max_vertices=grid_max_vertices,
        )
        rows = run_sweep(specs, out, workers=workers, api_key=api_key)
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    errors = [row for row in rows if row.get("status") == "error"]
    typer.echo(
        f"ran {len(rows)} cell(s), {len(rows) - len(errors)} ok, {len(errors)} error(s) -> {out}"
    )
    if errors:
        for row in errors[:5]:
            typer.echo(f"  {Path(row['image']).name}: {row.get('error')}", err=True)
        raise typer.Exit(code=1)


@app.command("report")
def report_cmd(
    results: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Sweep JSONL."),
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Report directory.")] = Path("report"),
    e2: Annotated[
        Path | None,
        typer.Option("--e2", exists=True, dir_okay=False, help="Optional E2 result JSON."),
    ] = None,
) -> None:
    """Generate figures, tables and index.html from sweep JSONL."""
    try:
        rows = load_sweep_rows(results)
        if not rows:
            raise ValueError(f"no rows in {results}")
        e2_result = json.loads(e2.read_text(encoding="utf-8")) if e2 is not None else None
        index = generate_report(rows, out, e2_result=e2_result)
    except (ValueError, OSError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote {index} ({len(rows)} rows)")


exp_app = typer.Typer(help="Experiment runners (E1, E2).", no_args_is_help=True)
app.add_typer(exp_app, name="exp")


@exp_app.command("e1")
def exp_e1_cmd(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("out/e1"),
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key (or DESMOS_API_KEY)."
    ),
    width: int = typer.Option(500, "--width", min=16),
    height: int = typer.Option(500, "--height", min=16),
    timeout_ms: int = typer.Option(30_000, "--timeout-ms", min=1000),
) -> None:
    """Run E1: render the candidate expressions in Desmos and save screenshots."""
    key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
    try:
        payload = run_e1(out, api_key=key, width=width, height=height, timeout_ms=timeout_ms)
    except (RuntimeError, ValueError, OSError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    ok = sum(1 for item in payload["candidates"] if item.get("ok"))
    typer.echo(f"E1: {ok}/{len(payload['candidates'])} candidates rendered -> {out}/results.json")


@exp_app.command("e2")
def exp_e2_cmd(
    self_results: Annotated[
        Path,
        typer.Option("--self", exists=True, dir_okay=False, help="Self-render sweep JSONL."),
    ],
    desmos_results: Annotated[
        Path,
        typer.Option("--desmos", exists=True, dir_okay=False, help="Desmos-render sweep JSONL."),
    ],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Optional E2 result JSON.")
    ] = None,
) -> None:
    """Run E2: correlate self-render and Desmos-render SSIM across configs."""
    result = e2_from_files(self_results, desmos_results)
    text = json.dumps(result, indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    typer.echo(text)


@app.command("ui")
def ui_cmd(
    out_dir: Annotated[
        Path, typer.Option("--out", "-o", help="Directory containing run artifacts.")
    ] = Path("out"),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8765, "--port", min=0, max=65535, help="Port (0 = random)."),
) -> None:
    """Serve the local studio dashboard to inspect pipeline runs visually."""
    try:
        serve_studio(out_dir, project_root=Path.cwd(), host=host, port=port)
    except OSError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except KeyboardInterrupt:
        pass


@app.command("demo")
def demo_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8766, "--port", min=0, max=65535, help="Port (0 = random)."),
    checkpoint: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Stroke model checkpoint (default: newest synthetic checkpoint).",
        ),
    ] = None,
    device: str = typer.Option("auto", "--device", help="Inference device: auto, cpu, or cuda."),
    max_side: int = typer.Option(
        512, "--max-side", min=64, max=2048, help="Max processed image side."
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="Desmos API key for Plot in Desmos (or DESMOS_API_KEY)."
    ),
) -> None:
    """Serve the minimal before/after upload demo."""
    from dcomp.studio.demo import serve_demo

    try:
        serve_demo(
            host=host,
            port=port,
            checkpoint=checkpoint,
            device=device,
            max_side=max_side,
            api_key=api_key,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except KeyboardInterrupt:
        pass


def main() -> None:
    load_dotenv()
    app()


if __name__ == "__main__":
    main()
