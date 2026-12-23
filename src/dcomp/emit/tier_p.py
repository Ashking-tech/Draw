"""Tier P emitter: one filled+stroked polygon expression per color layer."""

from __future__ import annotations

import json

from dcomp.emit.base import EmitResult, Expression
from dcomp.emit.latex import polygon_multi_latex
from dcomp.emit.textfile import render_graph_text
from dcomp.ir.model import Budget, Document, Layer


class TierPEmitter:
    """Emit one polygon expression per IR layer.

    Desmos polygons are single closed loops. Each layer expression carries
    one point list per outer ring (the multi-polygon form); holes are handled
    by paint-over, with layers ordered so enclosing layers draw first.
    """

    tier = "polygon"

    def __init__(self, *, precision: int = 3) -> None:
        if precision < 0:
            raise ValueError("precision must be >= 0")
        self.precision = precision

    def emit(self, doc: Document) -> EmitResult:
        expressions: list[Expression] = []
        layers_by_expr: dict[str, Layer] = {}
        vertex_total = 0
        for layer in doc.layers:
            outers = [ring for ring in layer.rings if ring.role == "outer"]
            if not outers:
                raise ValueError(f"layer {layer.id}: no outer rings")
            polygons: list[list[tuple[float, float]]] = []
            for ring in outers:
                points = ring.sampled if ring.sampled is not None else ring.vertices
                if len(points) < 3:
                    raise ValueError(
                        f"layer {layer.id} ring {ring.id}: polygon needs at least 3 points"
                    )
                polygons.append([(float(x), float(y)) for x, y in points])
                vertex_total += len(points)
            expressions.append(
                Expression(
                    id=layer.id,
                    latex=polygon_multi_latex(polygons, self.precision),
                    color=layer.color.hex,
                    fill_opacity=layer.fill_opacity,
                    line_opacity=layer.opacity,
                    lines=True,
                    fill=True,
                )
            )
            layers_by_expr[layer.id] = layer

        if not expressions:
            raise ValueError("emitter produced no expressions")

        state_bytes = len(
            json.dumps([expr.to_dict() for expr in expressions], ensure_ascii=False).encode("utf-8")
        )
        budget = Budget(
            expressions=len(expressions),
            vertices=vertex_total,
            curves=0,
            fills=len(expressions),
            estimated_state_bytes=state_bytes,
        )
        text = render_graph_text(expressions, layers_by_expr, tier=self.tier)
        return EmitResult(expressions=expressions, text=text, budget=budget)
