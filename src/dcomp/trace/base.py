"""Region/ring data shared by trace, fit, and assemble (pixel coordinates)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Coord = tuple[float, float]


@dataclass
class TracedSegment:
    kind: str  # "line" | "cubic"
    v0: int
    v1: int
    c1: Coord | None = None
    c2: Coord | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind, "v0": self.v0, "v1": self.v1}
        if self.kind == "cubic":
            data["c1"] = [self.c1[0], self.c1[1]]
            data["c2"] = [self.c2[0], self.c2[1]]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TracedSegment:
        c1 = data.get("c1")
        c2 = data.get("c2")
        return cls(
            kind=data["kind"],
            v0=int(data["v0"]),
            v1=int(data["v1"]),
            c1=(float(c1[0]), float(c1[1])) if c1 is not None else None,
            c2=(float(c2[0]), float(c2[1])) if c2 is not None else None,
        )


@dataclass
class TracedRing:
    id: str
    role: str  # "outer" | "hole"
    parent: str | None
    closed: bool
    area_px: float
    vertices: list[Coord]
    segments: list[TracedSegment]
    sampled: list[Coord] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "parent": self.parent,
            "closed": self.closed,
            "area_px": self.area_px,
            "vertices": [[x, y] for x, y in self.vertices],
            "segments": [seg.to_dict() for seg in self.segments],
            "sampled": [[x, y] for x, y in self.sampled] if self.sampled is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TracedRing:
        return cls(
            id=str(data["id"]),
            role=str(data["role"]),
            parent=data.get("parent"),
            closed=bool(data.get("closed", True)),
            area_px=float(data["area_px"]),
            vertices=[(float(p[0]), float(p[1])) for p in data["vertices"]],
            segments=[TracedSegment.from_dict(s) for s in data["segments"]],
            sampled=(
                [(float(p[0]), float(p[1])) for p in data["sampled"]]
                if data.get("sampled") is not None
                else None
            ),
        )


@dataclass
class Region:
    id: str
    label: int
    color_hex: str
    color_lab: tuple[float, float, float]
    area_px: float
    bbox_px: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    rings: list[TracedRing]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "color": {"hex": self.color_hex, "lab": list(self.color_lab)},
            "area_px": self.area_px,
            "bbox_px": list(self.bbox_px),
            "rings": [ring.to_dict() for ring in self.rings],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Region:
        return cls(
            id=str(data["id"]),
            label=int(data["label"]),
            color_hex=str(data["color"]["hex"]),
            color_lab=tuple(float(v) for v in data["color"]["lab"]),
            area_px=float(data["area_px"]),
            bbox_px=tuple(float(v) for v in data["bbox_px"]),
            rings=[TracedRing.from_dict(r) for r in data["rings"]],
        )


def cubic_point(p0: Coord, c1: Coord, c2: Coord, p1: Coord, t: float) -> Coord:
    mt = 1.0 - t
    a = mt * mt * mt
    b = 3.0 * mt * mt * t
    c = 3.0 * mt * t * t
    d = t * t * t
    return (
        a * p0[0] + b * c1[0] + c * c2[0] + d * p1[0],
        a * p0[1] + b * c1[1] + c * c2[1] + d * p1[1],
    )


def flatten_ring(ring: TracedRing, *, samples_per_cubic: int = 8) -> list[Coord]:
    """Flatten a traced ring to a closed polygon (first point not repeated)."""
    if not ring.vertices:
        return []
    pts: list[Coord] = [ring.vertices[0]]
    for seg in ring.segments:
        p0 = ring.vertices[seg.v0]
        p1 = ring.vertices[seg.v1]
        if seg.kind == "line" or seg.c1 is None or seg.c2 is None:
            pts.append(p1)
        else:
            for k in range(1, samples_per_cubic + 1):
                pts.append(cubic_point(p0, seg.c1, seg.c2, p1, k / samples_per_cubic))
    if len(pts) > 1 and math.dist(pts[0], pts[-1]) < 1e-6:
        pts.pop()
    return pts


def regions_to_dict(regions: list[Region]) -> dict[str, Any]:
    return {"layers": [region.to_dict() for region in regions]}


def regions_from_dict(data: dict[str, Any]) -> list[Region]:
    return [Region.from_dict(layer) for layer in data["layers"]]


def save_regions(regions: list[Region], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(regions_to_dict(regions), indent=2) + "\n", encoding="utf-8")
    return target


def load_regions(path: str | Path) -> list[Region]:
    return regions_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
