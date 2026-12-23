from __future__ import annotations

import math

import pytest

from dcomp.ir.model import CoordinateSystem, ViewBounds
from dcomp.ir.transform import graph_to_px, px_to_graph


def cs() -> CoordinateSystem:
    return CoordinateSystem(
        units_per_px=10 / 512,
        origin_px=[256.0, 256.0],
        view_bounds=ViewBounds(left=-10, right=10, bottom=-10, top=10),
    )


def test_centre_maps_to_origin() -> None:
    assert px_to_graph(256, 256, cs()) == pytest.approx((0.0, 0.0))


def test_y_axis_points_up() -> None:
    # moving down in pixels decreases graph y
    x0, y0 = px_to_graph(256, 156, cs())
    x1, y1 = px_to_graph(256, 356, cs())
    assert x0 == pytest.approx(x1) == 0.0
    assert y0 > 0 > y1
    assert y0 == pytest.approx(-y1)


def test_round_trip() -> None:
    system = cs()
    for x, y in [(0, 0), (512, 512), (123.5, 400.25), (256, 256)]:
        gx, gy = px_to_graph(x, y, system)
        rx, ry = graph_to_px(gx, gy, system)
        assert rx == pytest.approx(x)
        assert ry == pytest.approx(y)
        assert math.isfinite(gx) and math.isfinite(gy)
