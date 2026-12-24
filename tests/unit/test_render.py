from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dcomp.ir import load_document
from dcomp.render import (
    desmos_available,
    render_desmos,
    render_desmos_html,
    render_self,
    render_self_array,
    save_self_render,
)

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "triangle_ir.json"


def test_self_render_draws_centered_triangle() -> None:
    doc = load_document(GOLDEN)
    arr = render_self_array(doc)
    assert arr.shape == (512, 512, 3)
    assert arr.dtype == np.uint8
    non_white = np.any(arr < 250, axis=2)
    fraction = float(non_white.mean())
    # Triangle area is 15 graph^2; at 0.01953125 units/px that is ~15% of pixels.
    assert 0.10 < fraction < 0.20
    assert tuple(arr[0, 0]) == (255, 255, 255)
    assert tuple(arr[511, 511]) == (255, 255, 255)
    assert tuple(arr[256, 256]) != (255, 255, 255)


def test_self_render_image_and_save(tmp_path: Path) -> None:
    doc = load_document(GOLDEN)
    image = render_self(doc)
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    target = save_self_render(doc, tmp_path / "render-self.png")
    assert target.exists()
    with Image.open(target) as saved:
        assert saved.size == image.size


def test_desmos_render_requires_key_and_real_html() -> None:
    doc = load_document(GOLDEN)
    with pytest.raises(RuntimeError, match="API key"):
        render_desmos_html("<html></html>", "unused.png", width=10, height=10, api_key=None)
    with pytest.raises(RuntimeError, match="no real Desmos API key"):
        render_desmos_html(
            '<script src="...apiKey=__API_KEY__"></script>',
            "unused.png",
            width=10,
            height=10,
            api_key="key",
        )
    with pytest.raises(RuntimeError, match="API key"):
        render_desmos(doc, "<html></html>", "unused.png", api_key=None)


def test_desmos_render_without_playwright_fails_cleanly(tmp_path: Path) -> None:
    if desmos_available():
        pytest.skip("playwright installed; live browser path is covered by E1/E2")
    doc = load_document(GOLDEN)
    with pytest.raises(RuntimeError, match="playwright"):
        render_desmos(
            doc,
            '<script src="https://www.desmos.com/api/v1.11/calculator.js?apiKey=abc"></script>',
            tmp_path / "render.png",
            api_key="abc",
        )
