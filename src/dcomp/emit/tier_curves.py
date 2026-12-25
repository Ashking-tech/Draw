"""Tiers PL and C: coarse fill polygons + power-basis cubic outlines."""

from __future__ import annotations

import json

from dcomp.emit.base import EmitResult, Expression
from dcomp.emit.latex import cubic_latex, line_as_cubic_latex, polygon_latex
from dcomp.emit.textfile import render_graph_text
from dcomp.ir.curves import fill_points_for_ring
from dcomp.ir.model import Budget, Document, Layer
from dcomp.ir.selection import selected_curve_layer_ids


class TierCurveEmitter:
    """Shared implementation for PL (selected curves) and C (all curves)."""

    tier = "curve"
    select_all = True

    def __init__(
        self,
        *,
        precision: int = 3,
        top_layers: int | None = None,
    ) -> None:
        if precision < 0:
            raise ValueError("precision must be >= 0")
        if top_layers is not None and top_layers < 1:
            raise ValueError("top_layers must be >= 1")
        self.precision = precision
        self.top_layers = top_layers

    def _selected_ids(self, doc: Document) -> set[str]:
        if self.select_all:
            return {layer.id for layer in doc.layers}
        return selected_curve_layer_ids(doc, tier="pl", top_layers=self.top_layers)

    def emit(self, doc: Document) -> EmitResult:
        expressions: list[Expression] = []
        layers_by_expr: dict[str, Layer] = {}
        fill_vertices = 0
        curve_expressions = 0
        fill_count = 0
        selected_ids = self._selected_ids(doc)

        for layer in doc.layers:
            outers = [ring for ring in layer.rings if ring.role == "outer"]
            if not outers:
                raise ValueError(f"layer {layer.id}: no outer rings")
            selected = layer.id in selected_ids

            for ring_index, ring in enumerate(outers, start=1):
                points = fill_points_for_ring(ring)
                if len(points) < 3:
                    raise ValueError(
                        f"layer {layer.id} ring {ring.id}: polygon needs at least 3 points"
                    )
                fill_id = layer.id if len(outers) == 1 else f"{layer.id}__r{ring_index:02d}"
                fill_vertices += len(points)
                fill_count += 1
                expressions.append(
                    Expression(
                        id=fill_id,
                        latex=polygon_latex(points, self.precision),
                        color=layer.color.hex,
                        fill_opacity=layer.fill_opacity,
                        line_opacity=layer.opacity,
                        lines=False,
                        fill=True,
                    )
                )
                layers_by_expr[fill_id] = layer

                if not selected:
                    continue
                for seg_index, seg in enumerate(ring.segments, start=1):
                    p0 = (float(ring.vertices[seg.v0][0]), float(ring.vertices[seg.v0][1]))
                    p1 = (float(ring.vertices[seg.v1][0]), float(ring.vertices[seg.v1][1]))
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
                    expressions.append(
                        Expression(
                            id=f"{fill_id}__c{seg_index:03d}",
                            latex=latex,
                            color=layer.color.hex,
                            fill_opacity=0.0,
                            line_opacity=layer.opacity,
                            lines=True,
                            fill=False,
                        )
                    )
                    curve_expressions += 1

        if not expressions:
            raise ValueError("emitter produced no expressions")

        state_bytes = len(
            json.dumps([expr.to_dict() for expr in expressions], ensure_ascii=False).encode("utf-8")
        )
        budget = Budget(
            expressions=len(expressions),
            vertices=fill_vertices + 4 * curve_expressions,
            curves=curve_expressions,
            fills=fill_count,
            estimated_state_bytes=state_bytes,
        )
        text = render_graph_text(
            expressions, layers_by_expr, tier=self.tier, layer_count=len(doc.layers)
        )
        return EmitResult(expressions=expressions, text=text, budget=budget)


class TierPlEmitter(TierCurveEmitter):
    tier = "pl"
    select_all = False


class TierCEmitter(TierCurveEmitter):
    tier = "curve"
    select_all = True
