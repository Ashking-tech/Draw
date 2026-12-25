from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

torch = pytest.importorskip("torch")

from dcomp.cli import app  # noqa: E402
from dcomp.evaluate.stroke_metrics import (  # noqa: E402
    score_stroke_document,
    target_line_mask,
)
from dcomp.ir.strokes import StrokeDocument  # noqa: E402
from dcomp.render.strokes import rasterize_stroke_document  # noqa: E402

runner = CliRunner()


def _doc(offset: float = 0.0) -> StrokeDocument:
    return StrokeDocument.from_strokes(
        [
            [[10 + offset, 20], [20 + offset, 5], [40 + offset, 5], [50 + offset, 20]],
            [[12 + offset, 40], [25 + offset, 50], [38 + offset, 50], [52 + offset, 40]],
        ],
        image_width=64,
        image_height=64,
    )


def test_score_identical_strokes_is_perfect() -> None:
    doc = _doc()
    cov = rasterize_stroke_document(doc)
    target = cov >= 0.25
    score = score_stroke_document(doc, target)
    assert score.chamfer_distance_px == pytest.approx(0.0, abs=1e-5)
    assert score.precision_at_1px == pytest.approx(1.0)
    assert score.recall_at_1px == pytest.approx(1.0)
    assert score.f1_at_1px == pytest.approx(1.0)
    assert score.precision_at_2px == pytest.approx(1.0)
    assert score.recall_at_2px == pytest.approx(1.0)
    assert score.f1_at_2px == pytest.approx(1.0)
    assert score.stroke_count == 2
    assert score.render_ms >= 0.0
    assert score.to_dict()["image_width"] == 64


def test_shifted_strokes_score_worse_and_empty_cases() -> None:
    good = _doc()
    target = rasterize_stroke_document(good) >= 0.25
    shifted = _doc(offset=6.0)
    score = score_stroke_document(shifted, target)
    assert score.chamfer_distance_px > 1.0
    assert score.f1_at_1px < 0.95
    assert score.f1_at_2px < score.f1_at_1px or score.f1_at_2px < 0.95
    assert score.stroke_count == 2

    empty_doc = StrokeDocument(image_width=64, image_height=64, strokes=[])
    empty_target = np.zeros((64, 64), dtype=bool)
    both_empty = score_stroke_document(empty_doc, empty_target)
    assert both_empty.chamfer_distance_px == 0.0
    assert both_empty.f1_at_1px == 1.0

    missing = score_stroke_document(empty_doc, target)
    assert missing.precision_at_1px == 0.0 and missing.recall_at_1px == 0.0
    assert missing.chamfer_distance_px > 0
    extra = score_stroke_document(good, empty_target)
    assert extra.precision_at_1px == 0.0 and extra.recall_at_1px == 0.0
    assert extra.chamfer_distance_px > 0


def test_target_line_mask_array_and_rgb_image(tmp_path) -> None:
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[10:20, 15:25] = 0.9
    got = target_line_mask(mask, height=64, width=64)
    assert got.dtype == bool and got.sum() == 100
    with pytest.raises(ValueError, match="shape"):
        target_line_mask(mask, height=32, width=32)

    # RGB image goes through classic line extraction.
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(image).line([(8, 8), (54, 54)], fill="black", width=2)
    image_path = tmp_path / "line.png"
    image.save(image_path)
    rgb_mask = target_line_mask(image_path, height=64, width=64)
    assert rgb_mask.shape == (64, 64)
    assert int(rgb_mask.sum()) > 0


def test_score_strokes_cli(tmp_path) -> None:
    out = tmp_path / "score.json"
    invoked = runner.invoke(
        app,
        [
            "score-strokes",
            "assets/samples/hand_strokes.json",
            "--target",
            "assets/samples/hand_strokes_target.png",
            "-o",
            str(out),
        ],
    )
    assert invoked.exit_code == 0, invoked.output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["stroke_count"] == 10
    assert payload["f1_at_2px"] > 0.9
    assert payload["chamfer_distance_px"] >= 0.0
