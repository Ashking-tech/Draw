from __future__ import annotations

import pytest

from dcomp.assemble import assemble_document, build_coordinate_system
from dcomp.config import RunConfig
from dcomp.ir.io import dumps_document
from dcomp.trace.base import Region, TracedRing, TracedSegment


def square_region(
    region_id: str,
    label: int,
    box: tuple[float, float, float, float],
    *,
    color: str = "#336699",
) -> Region:
    xmin, ymin, xmax, ymax = box
    vertices = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    segments = [TracedSegment("line", i, (i + 1) % 4) for i in range(4)]
    ring = TracedRing(
        id=f"{region_id}/a",
        role="outer",
        parent=None,
        closed=True,
        area_px=(xmax - xmin) * (ymax - ymin),
        vertices=vertices,
        segments=segments,
    )
    return Region(
        id=region_id,
        label=label,
        color_hex=color,
        color_lab=(50.0, 1.0, -20.0),
        area_px=ring.area_px,
        bbox_px=box,
        rings=[ring],
    )


def asm(regions: list[Region], **kwargs):
    params = {
        "source_path": "synthetic.png",
        "source_sha256": "0" * 64,
        "width_px": 100,
        "height_px": 100,
        "config": RunConfig(colors=4, epsilon=1.0, output_mode="fill"),
        "created_utc": "2026-12-23T00:00:00Z",
    }
    params.update(kwargs)
    return assemble_document(regions, **params)


def test_coordinate_system_scales_longest_side_to_ten_units() -> None:
    cs = build_coordinate_system(640, 320)
    assert cs.units_per_px == pytest.approx(10 / 640)
    assert cs.origin_px == [320.0, 160.0]
    assert cs.view_bounds.left == pytest.approx(-5.0)
    assert cs.view_bounds.right == pytest.approx(5.0)
    assert cs.view_bounds.bottom == pytest.approx(-2.5)
    assert cs.view_bounds.top == pytest.approx(2.5)


def test_assemble_square_transform_and_metadata() -> None:
    region = square_region("r0001", 0, (0.0, 0.0, 100.0, 100.0))
    doc = asm([region], timings_ms={"preprocess": 1.0}, warnings=["w"])
    assert doc.metadata.created_utc == "2026-12-23T00:00:00Z"
    assert doc.metadata.source.width_px == 100
    assert doc.metadata.config["tier"] == "polygon"
    assert doc.metadata.warnings == ["w"]
    layer = doc.layers[0]
    assert layer.bbox == pytest.approx([-5.0, -5.0, 5.0, 5.0])
    assert layer.area == pytest.approx(100.0)
    assert layer.rings[0].vertices[0] == pytest.approx([-5.0, 5.0])
    assert layer.fill_opacity == pytest.approx(1.0)


def test_assemble_is_deterministic() -> None:
    regions = [
        square_region("r0001", 1, (0.0, 0.0, 60.0, 100.0), color="#aaaaaa"),
        square_region("r0002", 0, (60.0, 0.0, 100.0, 100.0), color="#222222"),
    ]
    a = asm(regions)
    b = asm(regions)
    assert dumps_document(a) == dumps_document(b)
    assert [(layer.z, layer.id) for layer in a.layers] == [(0, "r0001"), (1, "r0002")]


def test_enclosing_layer_painted_first_even_with_higher_label() -> None:
    parent = square_region("r0001", 3, (0.0, 0.0, 100.0, 100.0), color="#111111")
    child = square_region("r0002", 0, (25.0, 25.0, 75.0, 75.0), color="#eeeeee")
    doc = asm([child, parent])
    order = [layer.id for layer in doc.layers]
    assert order == ["r0001", "r0002"]
    assert [layer.z for layer in doc.layers] == [0, 1]


def test_empty_regions_rejected() -> None:
    with pytest.raises(ValueError, match="at least one region"):
        asm([])
