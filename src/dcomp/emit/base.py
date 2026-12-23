"""Emitter protocol and shared result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from dcomp.ir.model import Budget, Document


@dataclass(frozen=True)
class Expression:
    """One Desmos expression object, as consumed by the API and viewer."""

    id: str
    latex: str
    color: str
    fill_opacity: float = 0.9
    line_opacity: float = 1.0
    line_width: float = 1.5
    lines: bool = True
    fill: bool = True
    points: bool = False
    hidden: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "latex": self.latex,
            "color": self.color,
            "fillOpacity": self.fill_opacity,
            "lineOpacity": self.line_opacity,
            "lineWidth": self.line_width,
            "lines": self.lines,
            "fill": self.fill,
            "points": self.points,
            "hidden": self.hidden,
        }


@dataclass
class EmitResult:
    expressions: list[Expression]
    text: str
    budget: Budget


class Emitter(Protocol):
    tier: str

    def emit(self, doc: Document) -> EmitResult: ...
