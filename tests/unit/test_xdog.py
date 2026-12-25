from __future__ import annotations

import numpy as np
import pytest

from dcomp.trace.xdog import extract_xdog_line_map, extract_xdog_line_mask


def test_xdog_extracts_dark_line_on_white() -> None:
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)
    rgb[30:34, 8:56] = 0
    ink = extract_xdog_line_map(rgb)
    assert ink.shape == (64, 64)
    assert ink.dtype == np.float32
    assert 0.0 <= float(ink.min()) and float(ink.max()) <= 1.0
    assert float(ink[16, 16]) < 0.05
    assert float(ink[32, 32]) > 0.8
    mask = extract_xdog_line_mask(rgb)
    assert mask.dtype == bool
    assert mask[32, 32] and not mask[16, 16]


def test_xdog_flat_image_has_no_ink() -> None:
    white = np.full((32, 32, 3), 255, dtype=np.uint8)
    black = np.zeros((32, 32, 3), dtype=np.uint8)
    assert float(extract_xdog_line_map(white).max()) < 1e-4
    assert float(extract_xdog_line_map(black).max()) < 1e-4


def test_xdog_validates_inputs() -> None:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="HxWx3"):
        extract_xdog_line_map(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError, match="sigma"):
        extract_xdog_line_map(rgb, sigma=0.0)
    with pytest.raises(ValueError, match="k > 1"):
        extract_xdog_line_map(rgb, k=1.0)
    with pytest.raises(ValueError, match="phi"):
        extract_xdog_line_map(rgb, phi=0.0)
