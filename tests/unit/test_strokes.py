from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from dcomp.cli import app
from dcomp.emit.latex import cubic_latex
from dcomp.emit.strokes import (
    emit_stroke_document,
    plot_stroke_document,
    render_stroke_viewer_html,
)
from dcomp.ir.strokes import StrokeDocument, load_strokes, save_strokes
from dcomp.ir.transform import coordinate_system_for_image, px_to_graph

runner = CliRunner()


def test_stroke_document_roundtrip_and_validation(tmp_path: Path) -> None:
    strokes = [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]
    doc = StrokeDocument.from_strokes(strokes, image_width=10, image_height=10)
    assert doc.version == 1
    assert len(doc.strokes) == 1
    assert doc.strokes[0].p0 == (1.0, 2.0)

    data = doc.to_json_dict()
    assert data["strokes"] == strokes
    path = save_strokes(doc, tmp_path / "strokes.json")
    loaded = load_strokes(path)
    assert loaded.to_json_dict() == data
    # Also accepts the explicit {"points": ...} object form.
    alt = StrokeDocument.model_validate(
        {"version": 1, "image_width": 10, "image_height": 10, "strokes": [{"points": strokes[0]}]}
    )
    assert alt.to_json_dict() == data

    raw = np.asarray([[0.0, 0.0], [0.0, 0.0], [9.0, 9.0], [9.0, 9.0]])
    arr = StrokeDocument.from_strokes([raw], image_width=10, image_height=10)
    norm = arr.to_normalized()
    assert norm.shape == (1, 4, 2)
    assert np.allclose(norm[0, 0], [0.0, 0.0])
    assert np.allclose(norm[0, 3], [1.0, 1.0])
    assert arr.strokes[0].flipped().points == list(reversed(arr.strokes[0].points))

    with pytest.raises(ValueError, match="outside image bounds"):
        StrokeDocument.from_strokes(strokes, image_width=7, image_height=10)
    with pytest.raises(ValueError, match="finite"):
        StrokeDocument.from_strokes(
            [[[0.0, 0.0], [float("nan"), 1.0], [2.0, 2.0], [3.0, 3.0]]],
            image_width=10,
            image_height=10,
        )
    with pytest.raises(ValueError):
        StrokeDocument.model_validate(
            {"version": 1, "image_width": 10, "image_height": 10, "strokes": [[[0, 0]]]}
        )


def test_emit_stroke_document_y_flip_and_latex() -> None:
    strokes = [[[10.0, 20.0], [30.0, 20.0], [50.0, 60.0], [90.0, 80.0]]]
    doc = StrokeDocument.from_strokes(strokes, image_width=100, image_height=100)
    result = emit_stroke_document(doc, precision=4, line_width=2.5)
    assert len(result.expressions) == 1
    expr = result.expressions[0]
    assert expr.id == "s0001"
    assert expr.color == "#000000"
    assert expr.line_width == 2.5
    assert expr.line_opacity == 1.0
    assert expr.fill_opacity == 0.0
    assert expr.lines is True and expr.fill is False
    assert result.budget.curves == 1 and result.budget.vertices == 4

    cs = coordinate_system_for_image(100, 100)
    graph_pts = [px_to_graph(x, y, cs) for x, y in strokes[0]]
    expected = cubic_latex(*graph_pts, precision=4)
    assert expr.latex == expected
    # Pixel y grows downward, graph y grows upward: top point is positive y.
    assert graph_pts[0][1] > 0 > graph_pts[-1][1]
    assert not np.allclose([p[1] for p in graph_pts], [p[1] for p in strokes[0]])

    empty = StrokeDocument(image_width=10, image_height=10, strokes=[])
    empty_result = emit_stroke_document(empty)
    assert empty_result.expressions == []
    assert empty_result.budget.curves == 0
    with pytest.raises(ValueError, match="line_width"):
        emit_stroke_document(doc, line_width=0)


def test_viewer_and_plot_outputs(tmp_path: Path) -> None:
    sample = load_strokes("assets/samples/hand_strokes.json")
    assert len(sample.strokes) == 10
    result = emit_stroke_document(sample)
    html_plain = render_stroke_viewer_html(sample, result)
    assert "__API_KEY__" in html_plain
    assert "__EXPRESSIONS__" in html_plain
    assert "calculator.js?apiKey=" in html_plain
    html_key = render_stroke_viewer_html(sample, result, api_key="test-key")
    assert "test-key" in html_key
    assert "s0010" in html_key

    out = tmp_path / "demo"
    plotted = plot_stroke_document(sample, out, api_key="test-key")
    assert plotted.graph_text.exists() and plotted.viewer_html.exists()
    assert plotted.stroke_json.exists()
    assert "s0010" in plotted.viewer_html.read_text(encoding="utf-8")
    assert "\\left" in plotted.graph_text.read_text(encoding="utf-8")
    # Saved stroke JSON remains canonical.
    reloaded = load_strokes(plotted.stroke_json)
    assert len(reloaded.strokes) == 10

    cli_out = tmp_path / "cli-demo"
    invoked = runner.invoke(
        app, ["plot-strokes", "assets/samples/hand_strokes.json", "-o", str(cli_out)]
    )
    assert invoked.exit_code == 0, invoked.output
    assert (cli_out / "graph.txt").exists()
    assert "10 stroke" in invoked.output


def test_plot_stroke_document_overlay_embeds_data_uri(tmp_path: Path) -> None:
    sample = load_strokes("assets/samples/hand_strokes.json")
    result = emit_stroke_document(sample)
    html = render_stroke_viewer_html(
        sample,
        result,
        overlay_path=Path("assets/samples/hand_strokes_target.png"),
    )
    assert "data:image/png;base64," in html
    assert 'id="overlay"' in html
