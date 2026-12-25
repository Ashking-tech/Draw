from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from dcomp.assemble import assemble_document
from dcomp.cli import app
from dcomp.config import RunConfig
from dcomp.emit import TierLineEmitter, emit_document
from dcomp.evaluate.line_metrics import compute_line_metrics
from dcomp.ir import load_document
from dcomp.pipeline import run_pipeline
from dcomp.render import render_self_array
from dcomp.trace.base import Region, TracedRing, TracedSegment
from dcomp.trace.lineart import extract_line_mask

runner = CliRunner()


def line_image(path: Path) -> Path:
    arr = np.full((64, 80, 3), 255, dtype=np.uint8)
    arr[10:12, 10:70] = 0
    arr[10:54, 38:40] = 0
    arr[20:22, 12:26] = 0
    arr[42:44, 48:68] = 0
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def open_region() -> Region:
    vertices = [(5.0, 5.0), (30.0, 5.0), (30.0, 25.0)]
    segments = [
        TracedSegment("line", 0, 1),
        TracedSegment("line", 1, 2),
    ]
    ring = TracedRing(
        id="r0001/a",
        role="outer",
        parent=None,
        closed=False,
        area_px=0.0,
        vertices=vertices,
        segments=segments,
    )
    return Region(
        id="r0001",
        label=0,
        color_hex="#000000",
        color_lab=(0.0, 0.0, 0.0),
        area_px=0.0,
        bbox_px=(5.0, 5.0, 30.0, 25.0),
        rings=[ring],
    )


def test_open_stroke_ir_validates_and_emits_stroke_only() -> None:
    cfg = RunConfig(output_mode="line", precision=2)
    doc = assemble_document(
        [open_region()],
        source_path="synthetic-open.png",
        source_sha256="a" * 64,
        width_px=40,
        height_px=40,
        config=cfg,
        created_utc="2026-12-25T00:00:00Z",
    )
    ring = doc.layers[0].rings[0]
    assert ring.closed is False
    assert len(ring.vertices) == 3
    assert len(ring.segments) == 2
    assert doc.metadata.config["output_mode"] == "line"
    assert doc.layers[0].fill_opacity == 0.0

    result = TierLineEmitter(precision=2).emit(doc)
    assert len(result.expressions) == 2
    assert result.budget.fills == 0
    assert result.budget.curves == 2
    assert result.budget.vertices == 8
    assert all(expr.fill is False and expr.lines is True for expr in result.expressions)
    assert all("0\\le t\\le1" in expr.latex for expr in result.expressions)
    assert all("polygon" not in expr.latex for expr in result.expressions)
    assert "tier=line" in result.text
    assert "tier=line" in emit_document(doc, tier="line").text

    render = render_self_array(doc)
    assert render.shape == (40, 40, 3)
    assert np.any(render < 200)


def test_line_pipeline_default_artifacts_and_gate(tmp_path: Path) -> None:
    image = line_image(tmp_path / "line.png")
    out = tmp_path / "line-out"
    result = run_pipeline(image, out, RunConfig())
    doc = load_document(out / "04-graph.json")

    assert doc.metadata.config["output_mode"] == "line"
    assert doc.metadata.config["tier"] == "line"
    assert doc.budget.fills == 0
    assert doc.budget.expressions == doc.budget.curves
    assert doc.budget.expressions > 0
    assert len(doc.layers) == 1
    assert doc.layers[0].fill_opacity == 0.0
    assert (out / "01-line-mask.png").is_file()
    assert not (out / "01-labels.png").exists()
    assert (out / "02-regions.json").is_file()
    assert (out / "03-regions.json").is_file()
    assert (out / "render-self.png").is_file()
    assert "tier=line" in (out / "graph.txt").read_text(encoding="utf-8")
    assert "\\operatorname{polygon}" not in (out / "graph.txt").read_text(encoding="utf-8")
    assert "window.__EXPRESSIONS__" in (out / "viewer.html").read_text(encoding="utf-8")
    assert "tier=line" in result.emit_result.text
    timings = doc.metadata.stage_timings_ms
    assert {"preprocess", "trace", "fit", "assemble", "emit", "render"} <= set(timings)

    metrics = compute_line_metrics(out / "00-pre.png", out / "render-self.png")
    assert 0.0 <= metrics.stroke_f1 <= 1.0
    assert metrics.stroke_f1 > 0.5
    assert 0.0 <= metrics.dilated_edge_iou <= 1.0
    assert metrics.chamfer_distance_px >= 0.0
    assert -1.0 <= metrics.grayscale_ssim <= 1.0


def test_line_mode_respects_hard_caps(tmp_path: Path) -> None:
    image = line_image(tmp_path / "line.png")
    with pytest.raises(ValueError, match="budget exceeds hard caps"):
        run_pipeline(
            image,
            tmp_path / "capped",
            RunConfig(max_expressions=1, max_vertices=1000),
        )


def test_extract_line_mask_and_line_metric_bounds() -> None:
    arr = np.full((32, 32, 3), 255, dtype=np.uint8)
    arr[8:24, 15:17] = 0
    mask = extract_line_mask(arr)
    assert mask.dtype == bool
    assert mask.any()
    blank = np.full((32, 32, 3), 255, dtype=np.uint8)
    identical = compute_line_metrics(blank, blank)
    assert identical.stroke_f1 == pytest.approx(1.0)
    assert identical.chamfer_distance_px == pytest.approx(0.0)
    shifted = arr.copy()
    shifted[:, :] = 255
    shifted[8:24, 26:28] = 0
    diff = compute_line_metrics(arr, shifted, tolerance_px=1.0)
    assert diff.stroke_f1 < identical.stroke_f1
    assert diff.chamfer_distance_px > 0.0
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_line_metrics(arr, blank[:16, :16])


def test_cli_line_mode_and_line_eval(tmp_path: Path) -> None:
    image = line_image(tmp_path / "line.png")
    out = tmp_path / "cli-line"
    result = runner.invoke(
        app,
        ["run", str(image), "-o", str(out), "--output-mode", "line", "--precision", "2"],
    )
    assert result.exit_code == 0, result.output
    assert "mode=line" in result.output

    evaluated = runner.invoke(
        app,
        [
            "eval",
            str(out / "render-self.png"),
            "--reference",
            str(out / "00-pre.png"),
            "--mode",
            "line",
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    assert "stroke_f1" in evaluated.output
    assert "chamfer_distance_px" in evaluated.output
