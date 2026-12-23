"""Stage 4 — assemble: fitted regions (pixel space) -> IR v1.0 document."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from dcomp import __version__
from dcomp.config import RunConfig
from dcomp.ir.io import dumps_document
from dcomp.ir.model import (
    Budget,
    Color,
    CoordinateSystem,
    Document,
    Layer,
    Metadata,
    Ring,
    Segment,
    Source,
    ViewBounds,
)
from dcomp.ir.transform import px_to_graph
from dcomp.trace.base import Coord, Region
from dcomp.trace.topology import point_in_polygon

VIEW_PADDING_FRAC = 0.05


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_coordinate_system(width_px: int, height_px: int) -> CoordinateSystem:
    """Graph units: longest image side spans 10 units, origin at image centre."""
    if width_px < 1 or height_px < 1:
        raise ValueError("image dimensions must be >= 1")
    units_per_px = 10.0 / max(width_px, height_px)
    half_w = width_px * units_per_px / 2.0
    half_h = height_px * units_per_px / 2.0
    pad = max(half_w, half_h) * VIEW_PADDING_FRAC
    return CoordinateSystem(
        units_per_px=units_per_px,
        origin_px=[width_px / 2.0, height_px / 2.0],
        view_bounds=ViewBounds(
            left=-half_w - pad,
            right=half_w + pad,
            bottom=-half_h - pad,
            top=half_h + pad,
        ),
    )


def _convert_point(point: Coord, cs: CoordinateSystem) -> list[float]:
    gx, gy = px_to_graph(point[0], point[1], cs)
    return [gx, gy]


def _convert_bbox(bbox_px: tuple[float, float, float, float], cs: CoordinateSystem) -> list[float]:
    xmin, ymin, xmax, ymax = bbox_px
    left, top = px_to_graph(xmin, ymin, cs)
    right, bottom = px_to_graph(xmax, ymax, cs)
    return [min(left, right), min(bottom, top), max(left, right), max(bottom, top)]


def _convert_ring(region: Region, ring, cs: CoordinateSystem) -> Ring:
    scale2 = cs.units_per_px * cs.units_per_px
    segments: list[Segment] = []
    for seg in ring.segments:
        if seg.kind == "cubic":
            if seg.c1 is None or seg.c2 is None:
                raise ValueError(f"ring {ring.id}: cubic segment missing control points")
            segments.append(
                Segment(
                    kind="cubic",
                    v0=seg.v0,
                    v1=seg.v1,
                    c1=_convert_point(seg.c1, cs),
                    c2=_convert_point(seg.c2, cs),
                )
            )
        else:
            segments.append(Segment(kind="line", v0=seg.v0, v1=seg.v1))
    return Ring(
        id=ring.id,
        role=ring.role,
        parent=ring.parent,
        closed=ring.closed,
        area=max(0.0, ring.area_px * scale2),
        vertices=[_convert_point(p, cs) for p in ring.vertices],
        segments=segments,
        sampled=(
            [_convert_point(p, cs) for p in ring.sampled] if ring.sampled is not None else None
        ),
    )


def _outer_polygons(layer: Layer) -> list[list[tuple[float, float]]]:
    return [
        [(vertex[0], vertex[1]) for vertex in ring.vertices]
        for ring in layer.rings
        if ring.role == "outer"
    ]


def _paint_order(layers: list[Layer]) -> list[Layer]:
    """Order layers so enclosing polygons are drawn before enclosed ones.

    Paint-over holes only work if a layer's outer polygon is drawn before any
    layer whose outer ring lies inside it. Build that containment DAG and
    topologically sort it deterministically (largest area first on ties).
    """
    outers = {layer.id: _outer_polygons(layer) for layer in layers}
    edges: dict[str, set[str]] = {layer.id: set() for layer in layers}
    indegree: dict[str, int] = {layer.id: 0 for layer in layers}

    for parent in layers:
        parent_polys = outers[parent.id]
        if not parent_polys:
            continue
        for child in layers:
            if child.id == parent.id:
                continue
            contained = False
            for child_poly in outers[child.id]:
                if len(child_poly) < 3:
                    continue
                point = child_poly[0]
                if any(
                    len(parent_poly) >= 3 and point_in_polygon(point, parent_poly)
                    for parent_poly in parent_polys
                ):
                    contained = True
                    break
            if contained and child.id not in edges[parent.id]:
                edges[parent.id].add(child.id)
                indegree[child.id] += 1

    by_id = {layer.id: layer for layer in layers}
    ordered: list[Layer] = []
    remaining = set(by_id)
    while remaining:
        ready = [layer_id for layer_id in remaining if indegree[layer_id] == 0]
        if not ready:
            # Degenerate containment cycle: fall back to deterministic order.
            ready = list(remaining)
        ready.sort(key=lambda layer_id: (-by_id[layer_id].area, layer_id))
        chosen = ready[0]
        remaining.remove(chosen)
        ordered.append(by_id[chosen])
        for child in edges[chosen]:
            if child in remaining:
                indegree[child] -= 1

    for z_index, layer in enumerate(ordered):
        layer.z = z_index
    return ordered


def assemble_document(
    regions: Sequence[Region],
    *,
    source_path: str,
    source_sha256: str,
    width_px: int,
    height_px: int,
    config: RunConfig,
    timings_ms: dict[str, float] | None = None,
    warnings: Sequence[str] = (),
    created_utc: str | None = None,
) -> Document:
    """Convert fitted pixel-space regions into a validated IR document."""
    if not regions:
        raise ValueError("assemble requires at least one region")
    cs = build_coordinate_system(width_px, height_px)
    scale2 = cs.units_per_px * cs.units_per_px

    layers: list[Layer] = []
    for region in regions:
        if not region.rings:
            raise ValueError(f"region {region.id} has no rings")
        rings = [_convert_ring(region, ring, cs) for ring in region.rings]
        layers.append(
            Layer(
                id=region.id,
                z=int(region.label),
                color=Color(
                    hex=region.color_hex.lower(),
                    lab=[float(v) for v in region.color_lab],
                ),
                area=max(0.0, region.area_px * scale2),
                bbox=_convert_bbox(region.bbox_px, cs),
                saliency=1.0,
                opacity=1.0,
                fill_opacity=config.fill_opacity,
                rings=rings,
            )
        )

    layers = _paint_order(layers)
    layers.sort(key=lambda layer: (layer.z, -layer.area, layer.id))
    vertex_count = sum(len(ring.vertices) for layer in layers for ring in layer.rings)
    curve_count = sum(
        1
        for layer in layers
        for ring in layer.rings
        for seg in ring.segments
        if seg.kind == "cubic"
    )
    doc = Document(
        ir_version="1.0",
        metadata=Metadata(
            created_utc=created_utc or _utc_now(),
            code_version=__version__,
            source=Source(
                path=source_path,
                sha256=source_sha256,
                width_px=width_px,
                height_px=height_px,
            ),
            config=config.to_metadata_config(),
            stage_timings_ms=dict(timings_ms or {}),
            warnings=list(warnings),
        ),
        coordinate_system=cs,
        budget=Budget(
            expressions=len(layers),
            vertices=vertex_count,
            curves=curve_count,
            fills=len(layers),
            estimated_state_bytes=0,
        ),
        layers=layers,
    )
    doc.budget.estimated_state_bytes = len(dumps_document(doc).encode("utf-8"))
    return doc
