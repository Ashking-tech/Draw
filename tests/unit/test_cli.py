from __future__ import annotations

from pathlib import Path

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
