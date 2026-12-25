"""IR v1.0 data contract.

The single shared artifact between stages. Graph coordinates only (y-up, origin
at the image centre); the pixel<->graph transform lives in
``coordinate_system`` so downstream stages never think in pixels.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Coord = Annotated[list[float], Field(min_length=2, max_length=2)]
BBox = Annotated[list[float], Field(min_length=4, max_length=4)]
IRVersion = Literal["1.0"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _require_finite(values: list[float], label: str) -> list[float]:
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"{label} must contain only finite numbers")
    return values


class Source(_Model):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width_px: int = Field(ge=1)
    height_px: int = Field(ge=1)


class Metadata(_Model):
    created_utc: str = Field(min_length=1)
    code_version: str = Field(min_length=1)
    source: Source
    config: dict[str, Any] = Field(default_factory=dict)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ViewBounds(_Model):
    left: float
    right: float
    bottom: float
    top: float

    @model_validator(mode="after")
    def _check_bounds(self) -> ViewBounds:
        if not all(math.isfinite(v) for v in (self.left, self.right, self.bottom, self.top)):
            raise ValueError("view_bounds must be finite")
        if self.left >= self.right:
            raise ValueError("view_bounds.left must be < right")
        if self.bottom >= self.top:
            raise ValueError("view_bounds.bottom must be < top")
        return self


class CoordinateSystem(_Model):
    type: Literal["graph"] = "graph"
    units_per_px: float = Field(gt=0)
    origin_px: Coord
    y_axis: Literal["up"] = "up"
    view_bounds: ViewBounds

    @field_validator("units_per_px")
    @classmethod
    def _finite_scale(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("units_per_px must be finite")
        return value

    @field_validator("origin_px")
    @classmethod
    def _finite_origin(cls, value: list[float]) -> list[float]:
        return _require_finite(value, "origin_px")


class Budget(_Model):
    expressions: int = Field(ge=0)
    vertices: int = Field(ge=0)
    curves: int = Field(ge=0)
    fills: int = Field(ge=0)
    estimated_state_bytes: int = Field(ge=0)


class Color(_Model):
    hex: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    lab: Annotated[list[float], Field(min_length=3, max_length=3)]
    name: str | None = None

    @field_validator("lab")
    @classmethod
    def _finite_lab(cls, value: list[float]) -> list[float]:
        return _require_finite(value, "color.lab")


class Segment(_Model):
    kind: Literal["line", "cubic"]
    v0: int = Field(ge=0)
    v1: int = Field(ge=0)
    c1: Coord | None = None
    c2: Coord | None = None

    @field_validator("c1", "c2")
    @classmethod
    def _finite_controls(cls, value: list[float] | None) -> list[float] | None:
        if value is not None:
            _require_finite(value, "control point")
        return value

    @model_validator(mode="after")
    def _check_kind(self) -> Segment:
        if self.v0 == self.v1:
            raise ValueError("segment endpoints must differ")
        if self.kind == "cubic":
            if self.c1 is None or self.c2 is None:
                raise ValueError("cubic segments require c1 and c2")
        elif self.c1 is not None or self.c2 is not None:
            raise ValueError("line segments must not carry control points")
        return self


class Ring(_Model):
    id: str = Field(min_length=1)
    role: Literal["outer", "hole"]
    parent: str | None = None
    closed: bool = True
    area: float = Field(ge=0)
    # Closed rings are polygons (>=3 vertices/segments); open rings are
    # strokes/chains (>=2 vertices, >=1 segment).  See docs/GOAL.md M4.0.
    vertices: Annotated[list[Coord], Field(min_length=2)]
    segments: Annotated[list[Segment], Field(min_length=1)]
    sampled: list[Coord] | None = None

    @field_validator("area")
    @classmethod
    def _finite_area(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("ring area must be finite")
        return value

    @field_validator("vertices")
    @classmethod
    def _finite_vertices(cls, value: list[list[float]]) -> list[list[float]]:
        for coord in value:
            _require_finite(coord, "ring vertex")
        return value

    @field_validator("sampled")
    @classmethod
    def _finite_sampled(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is not None:
            for coord in value:
                _require_finite(coord, "sampled point")
        return value

    @model_validator(mode="after")
    def _check_ring(self) -> Ring:
        if self.role == "outer" and self.parent is not None:
            raise ValueError("outer rings must have parent=None")
        if self.role == "hole":
            if self.parent is None:
                raise ValueError("hole rings require a parent")
            if self.parent == self.id:
                raise ValueError("a ring cannot be its own parent")

        n = len(self.vertices)
        if self.closed and n < 3:
            raise ValueError(f"ring {self.id}: closed rings need at least 3 vertices")
        if self.closed and len(self.segments) < 3:
            raise ValueError(f"ring {self.id}: closed rings need at least 3 segments")
        expected = n if self.closed else n - 1
        if len(self.segments) != expected:
            raise ValueError(
                f"ring {self.id}: expected {expected} segments for {n} vertices, "
                f"got {len(self.segments)}"
            )
        for i, seg in enumerate(self.segments):
            expected_v1 = (i + 1) % n if self.closed else i + 1
            if seg.v0 != i or seg.v1 != expected_v1:
                raise ValueError(
                    f"ring {self.id}: segment {i} must connect vertex {i} -> {expected_v1}, "
                    f"got {seg.v0} -> {seg.v1}"
                )
        return self


class Layer(_Model):
    id: str = Field(min_length=1)
    z: int
    color: Color
    area: float = Field(ge=0)
    bbox: BBox
    saliency: float = Field(default=1.0, ge=0)
    opacity: float = Field(default=1.0, ge=0, le=1)
    fill_opacity: float = Field(default=0.9, ge=0, le=1)
    rings: Annotated[list[Ring], Field(min_length=1)]

    @field_validator("area", "saliency")
    @classmethod
    def _finite_nonneg(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("layer scalar must be finite")
        return value

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, value: list[float]) -> list[float]:
        _require_finite(value, "bbox")
        if value[0] > value[2] or value[1] > value[3]:
            raise ValueError("bbox must be [xmin, ymin, xmax, ymax]")
        return value

    @model_validator(mode="after")
    def _check_layer(self) -> Layer:
        ring_ids = [ring.id for ring in self.rings]
        if len(ring_ids) != len(set(ring_ids)):
            raise ValueError(f"layer {self.id}: duplicate ring ids")
        by_id = {ring.id: ring for ring in self.rings}
        for ring in self.rings:
            if ring.parent is not None and ring.parent not in by_id:
                raise ValueError(
                    f"layer {self.id}: ring {ring.id} parent {ring.parent!r} not in layer"
                )
        roles = [(0 if ring.role == "outer" else 1, -ring.area) for ring in self.rings]
        if roles != sorted(roles):
            raise ValueError(
                f"layer {self.id}: rings must be ordered outer first, then area descending"
            )
        return self


class Document(_Model):
    """A complete IR v1.0 document."""

    ir_version: IRVersion
    metadata: Metadata
    coordinate_system: CoordinateSystem
    budget: Budget
    layers: Annotated[list[Layer], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_document(self) -> Document:
        layer_ids = [layer.id for layer in self.layers]
        if len(layer_ids) != len(set(layer_ids)):
            raise ValueError("duplicate layer ids")
        keys = [(layer.z, -layer.area, layer.id) for layer in self.layers]
        if keys != sorted(keys):
            raise ValueError("layers must be ordered deterministically by (z asc, area desc, id)")
        ring_ids = [ring.id for layer in self.layers for ring in layer.rings]
        if len(ring_ids) != len(set(ring_ids)):
            raise ValueError("duplicate ring ids across document")
        return self
