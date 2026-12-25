from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from dcomp.cli import app
from dcomp.evaluate.report import aggregate_rows, generate_report
from dcomp.evaluate.sweep import (
    SweepSpec,
    existing_cells,
    expand_sweep,
    load_sweep_rows,
    run_sweep,
)

runner = CliRunner()


def tiny_image(path: Path) -> Path:
    arr = np.zeros((24, 32, 3), dtype=np.uint8)
    arr[:12, :16] = (220, 30, 30)
    arr[:12, 16:] = (30, 200, 40)
    arr[12:, :16] = (40, 60, 220)
    arr[12:, 16:] = (240, 240, 240)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_sweep_runs_and_resumes(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    results = tmp_path / "results" / "sweep.jsonl"
    specs = expand_sweep(
        [str(image)],
        colors=[2, 4],
        epsilons=[1.0],
        tiers=["polygon"],
        vertices=[8],
        renderer="self",
        out_root=str(tmp_path / "out"),
    )
    assert len(specs) == 2
    rows = run_sweep(specs, results, workers=2)
    assert len(rows) == 2
    assert all(row["status"] == "ok" for row in rows)
    assert len({row["cell"] for row in rows}) == 2
    assert existing_cells(results) == {row["cell"] for row in rows}

    loaded = load_sweep_rows(results)
    assert len(loaded) == 2
    for row in loaded:
        assert row["image"] == str(image)
        assert row["renderer"] == "self"
        assert set(row["config"]) == {
            "colors",
            "epsilon",
            "tier",
            "vertices",
            "seed",
            "fill_opacity",
            "bleed_px",
            "pl_top_layers",
            "trace_backend",
            "max_expressions",
            "max_vertices",
        }
        assert set(row["metrics"]) >= {
            "ssim",
            "ms_ssim",
            "boundary_iou",
            "delta_e_mean",
            "seam_delta_e",
            "frame_ms",
            "pan_latency_ms",
        }
        assert 0.0 <= row["metrics"]["ssim"] <= 1.0
        assert Path(row["artifacts"]["graph"]).exists()
        assert Path(row["artifacts"]["self"]).exists()
        assert Path(row["artifacts"]["reference"]).exists()
        assert row["budget"]["expressions"] == row["budget"]["fills"]

    # Resumable: re-running the same grid does nothing.
    assert run_sweep(specs, results, workers=1) == []
    assert len(load_sweep_rows(results)) == 2


def test_sweep_records_error_rows(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    spec = SweepSpec(
        image=str(image),
        colors=2,
        tier="text",
        renderer="self",
        out_root=str(tmp_path / "out"),
    )
    rows = run_sweep([spec], tmp_path / "err.jsonl", workers=1)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert "ValueError" in rows[0]["error"]


def test_aggregate_and_report_generation(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    specs = expand_sweep(
        [str(image)],
        colors=[2, 3],
        epsilons=[1.0],
        tiers=["polygon"],
        vertices=[8],
        renderer="self",
        out_root=str(tmp_path / "out"),
    )
    results = tmp_path / "sweep.jsonl"
    rows = run_sweep(specs, results, workers=1)
    aggregate = aggregate_rows(rows)
    assert aggregate["n_ok"] == 2
    assert aggregate["n_images"] == 1
    assert len(aggregate["groups"]) == 2
    assert "low" in aggregate["bootstrap_ssim_median_ci"]

    report = tmp_path / "report"
    index = generate_report(load_sweep_rows(results), report)
    assert index.exists()
    for rel in (
        "index.html",
        "metrics.json",
        "table-configs.md",
        "table-ablation.md",
        "methods.md",
        "figures/pareto.png",
    ):
        assert (report / rel).exists(), rel
    assert list((report / "figures" / "per-image").glob("*.png"))
    assert list((report / "figures" / "qualitative").glob("*.png"))
    payload = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
    assert payload["aggregates"]["n_ok"] == 2
    html_text = index.read_text(encoding="utf-8")
    assert "figures/pareto.png" in html_text
    assert "Threats to validity" in html_text


def test_cli_sweep_report_render_eval(tmp_path: Path) -> None:
    image = tiny_image(tmp_path / "tiny.png")
    results = tmp_path / "cli-sweep.jsonl"
    args = [
        "sweep",
        str(image),
        "--colors",
        "2",
        "--epsilon",
        "1.0",
        "--tier",
        "polygon",
        "--vertices",
        "8",
        "--renderer",
        "self",
        "--out",
        str(results),
        "--out-dir",
        str(tmp_path / "out"),
        "--workers",
        "1",
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    assert "ran 1 cell(s), 1 ok, 0 error(s)" in first.output
    second = runner.invoke(app, args)
    assert second.exit_code == 0, second.output
    assert "ran 0 cell(s)" in second.output

    report = tmp_path / "report"
    rep = runner.invoke(app, ["report", str(results), "-o", str(report)])
    assert rep.exit_code == 0, rep.output
    assert (report / "index.html").exists()

    row = load_sweep_rows(results)[0]
    graph = row["artifacts"]["graph"]
    rendered = tmp_path / "rendered.png"
    render_result = runner.invoke(app, ["render", graph, "--renderer", "self", "-o", str(rendered)])
    assert render_result.exit_code == 0, render_result.output
    assert rendered.exists()

    ev = runner.invoke(
        app,
        [
            "eval",
            str(rendered),
            "--reference",
            row["artifacts"]["reference"],
        ],
    )
    assert ev.exit_code == 0, ev.output
    assert '"ssim"' in ev.output
