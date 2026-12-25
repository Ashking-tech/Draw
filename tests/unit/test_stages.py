from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from dcomp.cli import app
from dcomp.config import RunConfig
from dcomp.fit import _ring_suffix
from dcomp.fit.curves import fit_ring_cubics, offset_closed_polygon
from dcomp.ir import load_document
from dcomp.pipeline import run_pipeline
from dcomp.preprocess.resize import preprocess_image
from dcomp.quantize.cleanup import cleanup_labels
from dcomp.quantize.kmeans import quantize
from dcomp.trace.base import TracedRing, TracedSegment
from dcomp.trace.potrace import parse_svg, potrace_available, trace_mask_potrace

runner = CliRunner()


def tiny_image(path: Path, size: tuple[int, int] = (32, 24)) -> Path:
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = (220, 30, 30)
    arr[: h // 2, w // 2 :] = (30, 200, 40)
    arr[h // 2 :, : w // 2] = (40, 60, 220)
    arr[h // 2 :, w // 2 :] = (240, 240, 240)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_preprocess_composites_alpha_and_limits_size() -> None:
    image = Image.new("RGBA", (1200, 600), (0, 0, 0, 0))
    image.putpixel((10, 10), (255, 0, 0, 255))
    out = preprocess_image(image, max_side=300)
    assert out.mode == "RGB"
    assert out.size == (300, 150)
    assert out.getpixel((299, 0)) == (255, 255, 255)

    small = Image.new("RGB", (10, 8), (1, 2, 3))
    assert preprocess_image(small, max_side=300).size == (10, 8)


def test_quantize_returns_contiguous_palette_and_labels() -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :16] = (10, 10, 10)
    arr[:, 16:] = (240, 240, 240)
    result = quantize(arr, k=4, seed=0)
    assert result.labels.shape == (32, 32)
    assert result.labels.dtype == np.uint8
    assert set(np.unique(result.labels).tolist()) == set(range(len(result.palette_hex)))
    assert len(result.palette_hex) == len(result.palette_lab) == len(result.palette_area_px)
    assert all(
        hex_color.startswith("#") and len(hex_color) == 7 for hex_color in result.palette_hex
    )
    assert sum(result.palette_area_px) == 32 * 32


def test_ring_suffix_handles_large_ring_counts() -> None:
    suffixes = [_ring_suffix(i) for i in range(800)]
    assert len(set(suffixes)) == 800
    assert suffixes[:3] == ["a", "b", "c"]
    assert suffixes[25] == "z"
    assert suffixes[26] == "aa"
    assert suffixes[51] == "az"
    assert suffixes[52] == "ba"
    assert suffixes[701] == "zz"
    assert suffixes[702] == "aaa"


def test_cleanup_drops_tiny_layer_and_compacts_labels() -> None:
    # Cluster 1 is a single pixel; dropping it must not leave stale indices.
    labels = np.zeros((8, 8), dtype=np.uint8)
    labels[:, 4:] = 2
    labels[0, 0] = 1
    centers = np.array([[10.0, 0.0, 0.0], [50.0, 0.0, 0.0], [90.0, 0.0, 0.0]])
    lab = centers.astype(np.float64)[labels]
    out_labels, out_centers = cleanup_labels(
        labels, centers, lab, merge_delta=1.0, min_area_frac=0.05
    )
    assert out_centers.shape == (2, 3)
    assert set(np.unique(out_labels).tolist()) == {0, 1}
    assert out_labels[0, 0] == 0
    assert out_labels.shape == (8, 8)


def test_potrace_parses_relative_svg_commands() -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<g transform="translate(0,10) scale(0.1,-0.1)">'
        '<path d="M10 50 l0 -20 l20 0 l0 20 z"/>'
        "</g></svg>"
    )
    rings = parse_svg(svg)
    assert len(rings) == 1
    ring = rings[0]
    assert len(ring.vertices) == 4
    xs = sorted({round(x, 3) for x, _ in ring.vertices})
    ys = sorted({round(y, 3) for _, y in ring.vertices})
    assert xs == [1.0, 3.0]
    assert ys == [5.0, 7.0]


def test_trace_mask_potrace_when_available() -> None:
    if not potrace_available():
        return
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    rings = trace_mask_potrace(mask)
    assert rings
    assert all(len(ring.vertices) >= 3 for ring in rings)


def test_end_to_end_pipeline_artifacts(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    out = tmp_path / "out"
    cfg = RunConfig(colors=4, epsilon=0.5, vertices_per_region=12, precision=2, output_mode="fill")
    result = run_pipeline(image, out, cfg)

    expected = [
        "00-pre.png",
        "01-labels.png",
        "01-palette.json",
        "02-regions.json",
        "03-regions.json",
        "04-graph.json",
        "graph.txt",
        "viewer.html",
    ]
    for name in expected:
        assert (out / name).exists(), name
    assert result.timings_ms.keys() >= {
        "preprocess",
        "quantize",
        "trace",
        "fit",
        "assemble",
        "emit",
    }
    doc = load_document(out / "04-graph.json")
    assert doc.budget.expressions == len(doc.layers)
    assert len(doc.layers) >= 2
    assert doc.metadata.stage_timings_ms.keys() >= {
        "preprocess",
        "quantize",
        "trace",
        "fit",
        "assemble",
        "emit",
    }
    with Image.open(out / "01-labels.png") as labels:
        assert labels.mode == "P"
        assert labels.size == (32, 24)
    palette = json.loads((out / "01-palette.json").read_text(encoding="utf-8"))
    assert len(palette) == len(doc.layers)
    assert all({"hex", "lab", "area_px"} <= set(entry) for entry in palette)
    graph_text = (out / "graph.txt").read_text(encoding="utf-8")
    assert "tier=polygon" in graph_text
    assert graph_text.count("\\operatorname{polygon}") == doc.budget.expressions
    viewer = (out / "viewer.html").read_text(encoding="utf-8")
    assert "window.__EXPRESSIONS__" in viewer
    assert "__API_KEY__" in viewer


def test_cli_run_and_view(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    out = tmp_path / "run-out"
    result = runner.invoke(
        app,
        [
            "run",
            str(image),
            "-o",
            str(out),
            "--colors",
            "4",
            "--epsilon",
            "0.5",
            "--vertices",
            "12",
            "--precision",
            "2",
            "--output-mode",
            "fill",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "wrote" in result.output
    assert "layers=" in result.output
    assert (out / "04-graph.json").exists()

    viewer = tmp_path / "custom-viewer.html"
    view_result = runner.invoke(
        app,
        ["view", str(out / "04-graph.json"), "-o", str(viewer), "--api-key", "TESTKEY"],
    )
    assert view_result.exit_code == 0, view_result.output
    assert "TESTKEY" in viewer.read_text(encoding="utf-8")


def test_cli_rejects_unknown_tier(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    result = runner.invoke(app, ["run", str(image), "-o", str(tmp_path / "o"), "--tier", "text"])
    assert result.exit_code == 2
    assert "ERROR" in result.output


def test_curve_tier_pipeline_and_bleed(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    out = tmp_path / "curve-out"
    cfg = RunConfig(
        colors=4,
        epsilon=0.5,
        tier="curve",
        vertices_per_region=12,
        precision=2,
        bleed_px=0.25,
        output_mode="fill",
    )
    result = run_pipeline(image, out, cfg)
    doc = load_document(out / "04-graph.json")
    assert doc.budget.curves > 0
    assert doc.budget.expressions == doc.budget.fills + doc.budget.curves
    assert any("t^{3}" in expr.latex for expr in result.emit_result.expressions)
    assert (out / "render-self.png").exists()
    assert "tier=curve" in (out / "graph.txt").read_text(encoding="utf-8")


def test_hard_cap_falls_back_to_polygon_then_raises(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    out = tmp_path / "fallback-out"
    cfg = RunConfig(
        colors=4,
        epsilon=0.5,
        tier="curve",
        vertices_per_region=12,
        precision=2,
        max_expressions=4,
        max_vertices=1000,
        output_mode="fill",
    )
    result = run_pipeline(image, out, cfg)
    doc = load_document(out / "04-graph.json")
    assert doc.budget.expressions <= 4
    assert doc.budget.curves == 0
    assert doc.metadata.config["tier"] == "polygon"
    assert any("fell back to tier polygon" in warning for warning in result.warnings)
    assert "tier=polygon" in (out / "graph.txt").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="budget exceeds hard caps"):
        run_pipeline(
            image,
            tmp_path / "error-out",
            RunConfig(
                colors=4,
                epsilon=0.5,
                vertices_per_region=12,
                max_expressions=1,
                max_vertices=1000,
                output_mode="fill",
            ),
        )


def test_cubic_merge_monotonic_and_outward_bleed() -> None:
    n = 12
    radius = 30.0
    vertices = [
        (
            50.0 + radius * math.cos(2 * math.pi * i / n),
            50.0 + radius * math.sin(2 * math.pi * i / n),
        )
        for i in range(n)
    ]
    segments = []
    for i in range(n):
        p0 = vertices[i]
        p1 = vertices[(i + 1) % n]
        # Cubic controls on the chord: exercises the merge pass while keeping
        # the ring simple and closed.
        c1 = (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0)
        c2 = (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0)
        segments.append(TracedSegment("cubic", i, (i + 1) % n, c1, c2))

    def ring() -> TracedRing:
        return TracedRing(
            id="r0001/a",
            role="outer",
            parent=None,
            closed=True,
            area_px=100.0,
            vertices=list(vertices),
            segments=list(segments),
        )

    counts = []
    for eps in (0.05, 0.5, 5.0):
        fitted, _ = fit_ring_cubics(ring(), epsilon=eps, vertices_per_region=48)
        assert fitted is not None
        counts.append(len(fitted.segments))
    assert counts == sorted(counts, reverse=True)
    assert counts[0] >= counts[-1] >= 3

    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    bled = offset_closed_polygon(square, 1.0)
    assert bled[0] == pytest.approx((-1.0, -1.0))
    assert bled[1] == pytest.approx((11.0, -1.0))
    assert bled[2] == pytest.approx((11.0, 11.0))
    assert bled[3] == pytest.approx((-1.0, 11.0))
