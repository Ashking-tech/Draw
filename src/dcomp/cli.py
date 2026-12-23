"""dcomp command-line interface (wiring only; algorithms live in stages)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from dcomp import __version__
from dcomp.config import resolve_config
from dcomp.emit import emit_document, render_viewer_html
from dcomp.ir import load_document
from dcomp.pipeline import overlay_data_uri, run_pipeline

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
    tier: str | None = typer.Option(None, "--tier", help="Emitter tier (M1: polygon)."),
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
        "colors": colors,
        "epsilon": epsilon,
        "tier": tier,
        "vertices_per_region": vertices,
        "precision": precision,
        "seed": seed,
        "trace_backend": trace_backend,
        "fill_opacity": fill_opacity,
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
