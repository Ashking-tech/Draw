"""Stroke-only emitter for monochrome line art (M4.0).

Every ring segment becomes one Desmos parametric cubic/line expression.
Closed and open rings are both supported; no fill polygons are emitted.
"""

from __future__ import annotations

import json

from dcomp.emit.base import EmitResult, Expression
from dcomp.emit.latex import cubic_latex, line_as_cubic_latex
from dcomp.emit.textfile import render_graph_text
from dcomp.ir.model import Budget, Document, Layer


class TierLineEmitter:
    tier = "line"

    def __init__(self, *, precision: int = 3) -> None:
        if precision < 0:
            raise ValueError("precision must be >= 0")
        self.precision = precision

    def _stroke_width(self, doc: Document) -> float:
        raw = doc.metadata.config.get("stroke_width", 1.5)
        try:
            width = float(raw)
        except (TypeError, ValueError):
            width = 1.5
        if not width > 0:
            width = 1.5
        return width

    def emit(self, doc: Document) -> EmitResult:
        expressions: list[Expression] = []
        layers_by_expr: dict[str, Layer] = {}
        width = self._stroke_width(doc)

        for layer in doc.layers:
            for ring_index, ring in enumerate(layer.rings, start=1):
                for seg_index, seg in enumerate(ring.segments, start=1):
                    p0 = (
                        float(ring.vertices[seg.v0][0]),
                        float(ring.vertices[seg.v0][1]),
                    )
                    p1 = (
                        float(ring.vertices[seg.v1][0]),
                        float(ring.vertices[seg.v1][1]),
                    )
                    if seg.kind == "cubic":
                        if seg.c1 is None or seg.c2 is None:
                            raise ValueError(
                                f"layer {layer.id} ring {ring.id}: cubic missing controls"
                            )
                        c1 = (float(seg.c1[0]), float(seg.c1[1]))
                        c2 = (float(seg.c2[0]), float(seg.c2[1]))
                        latex = cubic_latex(p0, c1, c2, p1, precision=self.precision)
                    else:
                        latex = line_as_cubic_latex(p0, p1, precision=self.precision)
                    expr_id = f"{layer.id}__r{ring_index:02d}__s{seg_index:03d}"
                    expressions.append(
                        Expression(
                            id=expr_id,
                            latex=latex,
                            color=layer.color.hex,
                            fill_opacity=0.0,
                            line_opacity=layer.opacity,
                            line_width=width,
                            lines=True,
                            fill=False,
                        )
                    )
                    layers_by_expr[expr_id] = layer

        if not expressions:
            raise ValueError("line emitter produced no expressions")

        state_bytes = len(
            json.dumps([expr.to_dict() for expr in expressions], ensure_ascii=False).encode("utf-8")
        )
        budget = Budget(
            expressions=len(expressions),
            vertices=4 * len(expressions),
            curves=len(expressions),
            fills=0,
            estimated_state_bytes=state_bytes,
        )
        text = render_graph_text(
            expressions, layers_by_expr, tier=self.tier, layer_count=len(doc.layers)
        )
        return EmitResult(expressions=expressions, text=text, budget=budget)
