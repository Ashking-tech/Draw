"""Canonical stroke interchange format (goal.md / plan.md).

A stroke document is a full-image list of cubic Bézier strokes in **pixel
coordinates**, y-down, with each stroke represented by four control points
``(p0, c1, c2, p3)``.  This is the shared output format for the classical
baseline and the learned predictor, and the input to the Desmos emitter and
evaluation harness.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Coord = Annotated[list[float], Field(min_length=2, max_length=2)]
STROKE_JSON_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _finite_coord(value: list[float], label: str) -> list[float]:
    for number in value:
        if not math.isfinite(float(number)):
            raise ValueError(f"{label} must contain finite numbers")
    return [float(value[0]), float(value[1])]


class Stroke(_Model):
    """One cubic Bézier: control points ``[p0, c1, c2, p3]`` in pixels."""

    points: Annotated[list[Coord], Field(min_length=4, max_length=4)]

    @field_validator("points")
    @classmethod
    def _finite_points(cls, value: list[list[float]]) -> list[list[float]]:
        return [_finite_coord(point, "stroke point") for point in value]

    @property
    def p0(self) -> tuple[float, float]:
        return (self.points[0][0], self.points[0][1])

    @property
    def c1(self) -> tuple[float, float]:
        return (self.points[1][0], self.points[1][1])

    @property
    def c2(self) -> tuple[float, float]:
        return (self.points[2][0], self.points[2][1])

    @property
    def p3(self) -> tuple[float, float]:
        return (self.points[3][0], self.points[3][1])

    def flipped(self) -> Stroke:
        """Return the same curve parameterized from p3 back to p0."""
        return Stroke(points=list(reversed(self.points)))


class StrokeDocument(_Model):
    """Canonical full-image stroke JSON document."""

    version: Literal[1] = STROKE_JSON_VERSION
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    strokes: list[Stroke] = Field(default_factory=list)

    @field_validator("strokes", mode="before")
    @classmethod
    def _coerce_stroke_items(cls, value: Any) -> Any:
        # Canonical JSON stores each stroke as its 4-point list; also accept
        # {"points": [...]} and Stroke instances for convenience.
        if not isinstance(value, (list, tuple)):
            return value
        items: list[Any] = []
        for item in value:
            if isinstance(item, (Stroke, dict)):
                items.append(item)
            else:
                items.append({"points": item})
        return items

    @model_validator(mode="after")
    def _check_bounds(self) -> StrokeDocument:
        eps = 1e-4
        max_x = float(self.image_width - 1)
        max_y = float(self.image_height - 1)
        for index, stroke in enumerate(self.strokes):
            for point in stroke.points:
                if not (-eps <= point[0] <= max_x + eps and -eps <= point[1] <= max_y + eps):
                    raise ValueError(
                        f"stroke {index} point {point} is outside image bounds "
                        f"x in [0,{max_x}], y in [0,{max_y}]"
                    )
        return self

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "strokes": [[list(point) for point in stroke.points] for stroke in self.strokes],
        }

    def to_normalized(
        self,
        *,
        patch_origin: tuple[float, float] = (0.0, 0.0),
        patch_size: int | None = None,
    ) -> np.ndarray:
        """Return strokes as ``(N, 4, 2)`` normalized coordinates.

        By default normalizes against the full image ``(0..W-1, 0..H-1)``.
        When ``patch_size`` is given, coordinates are relative to a square
        patch whose top-left pixel is ``patch_origin``.
        """
        width_span = float((patch_size if patch_size is not None else self.image_width) - 1)
        height_span = float((patch_size if patch_size is not None else self.image_height) - 1)
        width_span = max(width_span, 1.0)
        height_span = max(height_span, 1.0)
        ox, oy = float(patch_origin[0]), float(patch_origin[1])
        out = np.zeros((len(self.strokes), 4, 2), dtype=np.float32)
        for i, stroke in enumerate(self.strokes):
            for j, point in enumerate(stroke.points):
                out[i, j, 0] = (point[0] - ox) / width_span
                out[i, j, 1] = (point[1] - oy) / height_span
        return out

    @classmethod
    def from_strokes(
        cls,
        strokes: list[list[list[float]]] | np.ndarray,
        *,
        image_width: int,
        image_height: int,
    ) -> StrokeDocument:
        items = []
        for stroke in strokes:
            points = [[float(point[0]), float(point[1])] for point in stroke]
            items.append(Stroke(points=points))
        return cls(image_width=int(image_width), image_height=int(image_height), strokes=items)


def load_strokes(path: str | Path) -> StrokeDocument:
    """Load and validate a stroke JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return StrokeDocument.model_validate(data)


def save_strokes(doc: StrokeDocument, path: str | Path) -> Path:
    """Write deterministic stroke JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(doc.to_json_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def normalized_to_image_points(
    points: np.ndarray,
    *,
    patch_origin: tuple[float, float],
    patch_size: int,
) -> np.ndarray:
    """Map normalized patch points ``(..., 2)`` to full-image pixel coords."""
    arr = np.asarray(points, dtype=np.float64)
    out = arr.copy()
    span = max(int(patch_size) - 1, 1)
    out[..., 0] = arr[..., 0] * span + float(patch_origin[0])
    out[..., 1] = arr[..., 1] * span + float(patch_origin[1])
    return out


def clips_to_image(points: np.ndarray, *, image_width: int, image_height: int) -> np.ndarray:
    """Clip pixel points to the canonical image bounds."""
    arr = np.asarray(points, dtype=np.float64).copy()
    arr[..., 0] = np.clip(arr[..., 0], 0.0, float(image_width - 1))
    arr[..., 1] = np.clip(arr[..., 1], 0.0, float(image_height - 1))
    return arr


__all__ = [
    "STROKE_JSON_VERSION",
    "Stroke",
    "StrokeDocument",
    "clips_to_image",
    "load_strokes",
    "normalized_to_image_points",
    "save_strokes",
]
