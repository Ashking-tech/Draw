"""Tier P emitter: one filled+stroked polygon expression per outer ring."""

from __future__ import annotations

import json

from dcomp.emit.base import EmitResult, Expression
from dcomp.emit.latex import polygon_latex
from dcomp.emit.textfile import render_graph_text
from dcomp.ir.model import Budget, Document, Layer


class TierPEmitter:
    """Emit one closed ``polygon(...)`` expression per outer ring.

    E1 verified that Desmos ``polygon`` takes a single ring (flat point
    arguments or one point list); ``polygon([ring1], [ring2])`` connects
    corresponding vertices with line segments instead of drawing two rings.
    Multiple outer rings are therefore emitted as separate expressions in the
    same layer color. Holes are handled by paint-over, with layers ordered so
    enclosing layers draw first.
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
            for ring_index, ring in enumerate(outers, start=1):
                points = ring.sampled if ring.sampled is not None else ring.vertices
                if len(points) < 3:
                    raise ValueError(
                        f"layer {layer.id} ring {ring.id}: polygon needs at least 3 points"
                    )
                coords = [(float(x), float(y)) for x, y in points]
                vertex_total += len(coords)
                expr_id = layer.id if len(outers) == 1 else f"{layer.id}__r{ring_index:02d}"
                expressions.append(
                    Expression(
                        id=expr_id,
                        latex=polygon_latex(coords, self.precision),
                        color=layer.color.hex,
                        fill_opacity=layer.fill_opacity,
                        line_opacity=layer.opacity,
                        lines=True,
                        fill=True,
                    )
                )
                layers_by_expr[expr_id] = layer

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
        text = render_graph_text(
            expressions, layers_by_expr, tier=self.tier, layer_count=len(doc.layers)
        )
        return EmitResult(expressions=expressions, text=text, budget=budget)
