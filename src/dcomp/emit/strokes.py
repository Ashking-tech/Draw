"""Stroke JSON -> Desmos expressions and viewer (plan.md Phase 1)."""

from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path

from dcomp.emit.base import EmitResult, Expression
from dcomp.emit.latex import cubic_latex
from dcomp.emit.viewer import render_viewer_html_for_bounds
from dcomp.ir.model import Budget
from dcomp.ir.strokes import StrokeDocument
from dcomp.ir.transform import coordinate_system_for_image, px_to_graph

DEFAULT_STROKE_WIDTH = 1.5
INK_HEX = "#000000"


@dataclass(frozen=True)
class StrokePlotResult:
    out_dir: Path
    stroke_json: Path
    graph_text: Path
    viewer_html: Path
    emit_result: EmitResult


def _stroke_points_graph(
    stroke: list[list[float]], width: int, height: int
) -> list[tuple[float, float]]:
    cs = coordinate_system_for_image(width, height)
    converted = []
    for x, y in stroke:
        gx, gy = px_to_graph(float(x), float(y), cs)
        converted.append((gx, gy))
    return converted


def emit_stroke_document(
    doc: StrokeDocument,
    *,
    precision: int = 3,
    line_width: float = DEFAULT_STROKE_WIDTH,
) -> EmitResult:
    """Emit one Desmos parametric cubic expression per stroke.

    Pixel coordinates are y-down; the graph transform flips y-up as required by
    the Desmos canvas.
    """
    if not line_width > 0:
        raise ValueError("line_width must be > 0")
    width = float(line_width)
    expressions: list[Expression] = []
    for index, stroke in enumerate(doc.strokes, start=1):
        pts = _stroke_points_graph(stroke.points, doc.image_width, doc.image_height)
        p0, c1, c2, p1 = pts
        latex = cubic_latex(p0, c1, c2, p1, precision=precision)
        expressions.append(
            Expression(
                id=f"s{index:04d}",
                latex=latex,
                color=INK_HEX,
                fill_opacity=0.0,
                line_opacity=1.0,
                line_width=width,
                lines=True,
                fill=False,
            )
        )
    lines = [
        f"# dcomp stroke plot | {doc.image_width}x{doc.image_height} px | "
        f"strokes={len(expressions)} | precision={precision}"
    ]
    for expr in expressions:
        lines.append(expr.latex)
    text = "\n".join(lines) + "\n"
    state_bytes = len(
        json.dumps([expr.to_dict() for expr in expressions], ensure_ascii=False).encode("utf-8")
    )
    budget = Budget(
        expressions=len(expressions),
        vertices=4 * len(expressions),
        curves=len(expressions),
        fills=0,
        estimated_state_bytes=state_bytes,
    )
    return EmitResult(expressions=expressions, text=text, budget=budget)


def render_stroke_viewer_html(
    doc: StrokeDocument,
    emit_result: EmitResult,
    *,
    api_key: str | None = None,
    overlay_path: str | Path | None = None,
    overlay_data_uri: str | None = None,
    screenshot: bool = False,
) -> str:
    """Return an HTML page that loads Desmos and plots the stroke expressions."""
    if overlay_data_uri is None and overlay_path is not None:
        src = Path(overlay_path)
        mime = mimetypes.guess_type(src.name)[0] or "image/png"
        encoded = base64.b64encode(src.read_bytes()).decode("ascii")
        overlay_data_uri = f"data:{mime};base64,{encoded}"
    cs = coordinate_system_for_image(doc.image_width, doc.image_height)
    return render_viewer_html_for_bounds(
        cs.view_bounds,
        emit_result.expressions,
        title=f"dcomp stroke plot — {len(emit_result.expressions)} strokes",
        api_key=api_key,
        overlay_data_uri=overlay_data_uri,
        screenshot=screenshot,
    )


def plot_stroke_document(
    doc: StrokeDocument,
    out_dir: str | Path,
    *,
    precision: int = 3,
    line_width: float = DEFAULT_STROKE_WIDTH,
    api_key: str | None = None,
    overlay_path: str | Path | None = None,
) -> StrokePlotResult:
    """Write strokes.json, graph.txt and viewer.html for a stroke document."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stroke_json = out / "strokes.json"
    stroke_json.write_text(
        json.dumps(doc.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result = emit_stroke_document(doc, precision=precision, line_width=line_width)
    graph_text = out / "graph.txt"
    graph_text.write_text(result.text, encoding="utf-8")
    viewer_html = out / "viewer.html"
    viewer_html.write_text(
        render_stroke_viewer_html(
            doc,
            result,
            api_key=api_key,
            overlay_path=overlay_path,
        ),
        encoding="utf-8",
    )
    return StrokePlotResult(
        out_dir=out,
        stroke_json=stroke_json,
        graph_text=graph_text,
        viewer_html=viewer_html,
        emit_result=result,
    )


__all__ = [
    "DEFAULT_STROKE_WIDTH",
    "StrokePlotResult",
    "emit_stroke_document",
    "plot_stroke_document",
    "render_stroke_viewer_html",
]
