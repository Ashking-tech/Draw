from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from dcomp import __version__
from dcomp.cli import app

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "triangle_ir.json"
runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_validate_golden_ok() -> None:
    result = runner.invoke(app, ["validate", str(GOLDEN)])
    assert result.exit_code == 0, result.output
    assert "OK" in result.output
    assert "layers=1" in result.output
    assert "vertices=3" in result.output


def test_validate_bad_document_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"ir_version": "1.0"}', encoding="utf-8")
    result = runner.invoke(app, ["validate", str(bad)])
    assert result.exit_code == 2
    assert "INVALID" in result.output


def test_demo_help_lists_upload_server_options() -> None:
    result = runner.invoke(app, ["demo", "--help"])
    assert result.exit_code == 0, result.output
    for option in ("--port", "--checkpoint", "--device", "--max-side"):
        assert option in result.output


def test_classical_help_lists_baseline_options() -> None:
    result = runner.invoke(app, ["classical", "--help"])
    assert result.exit_code == 0, result.output
    for option in ("--threshold", "--tolerance", "--max-strokes", "--max-side"):
        assert option in result.output


def test_classical_cli_writes_stroke_document(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from PIL import Image

    from dcomp.ir.strokes import load_strokes

    image_path = tmp_path / "line.png"
    pixels = [[255, 255, 255] for _ in range(96 * 96)]
    for y in range(42, 46):
        for x in range(10, 86):
            pixels[y * 96 + x] = [0, 0, 0]
    image = Image.new("RGB", (96, 96))
    image.putdata([tuple(p) for p in pixels])
    image.save(image_path)
    out_path = tmp_path / "classical.json"
    result = runner.invoke(
        app,
        ["classical", str(image_path), "-o", str(out_path), "--max-strokes", "50"],
    )
    assert result.exit_code == 0, result.output
    assert "wrote" in result.output and "f1_at_2px" in result.output
    doc = load_strokes(out_path)
    assert (doc.image_width, doc.image_height) == (96, 96)
    assert len(doc.strokes) >= 1
