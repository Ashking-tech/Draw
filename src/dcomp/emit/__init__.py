"""Stage 5 — emit: IR -> LaTeX expressions, graph.txt, viewer.html."""

from __future__ import annotations

from dcomp.emit.base import EmitResult, Emitter, Expression
from dcomp.emit.selection import select_tier, selected_curve_layer_ids
from dcomp.emit.tier_curves import TierCEmitter, TierCurveEmitter, TierPlEmitter
from dcomp.emit.tier_line import TierLineEmitter
from dcomp.emit.tier_p import TierPEmitter
from dcomp.emit.viewer import render_viewer_html
from dcomp.ir.model import Document


def get_emitter(
    tier: str,
    *,
    precision: int = 3,
    top_layers: int | None = None,
) -> Emitter:
    if tier == "polyline":
        tier = "pl"
    if tier == "polygon":
        return TierPEmitter(precision=precision)
    if tier == "pl":
        return TierPlEmitter(precision=precision, top_layers=top_layers)
    if tier == "curve":
        return TierCEmitter(precision=precision, top_layers=top_layers)
    if tier == "line":
        return TierLineEmitter(precision=precision)
    raise NotImplementedError(
        f"tier {tier!r} is not implemented; available tiers: polygon, pl, curve, line"
    )


def emit_document(
    doc: Document,
    *,
    tier: str = "polygon",
    precision: int = 3,
    top_layers: int | None = None,
) -> EmitResult:
    return get_emitter(tier, precision=precision, top_layers=top_layers).emit(doc)


__all__ = [
    "EmitResult",
    "Emitter",
    "Expression",
    "TierCEmitter",
    "TierCurveEmitter",
    "TierLineEmitter",
    "TierPEmitter",
    "TierPlEmitter",
    "emit_document",
    "get_emitter",
    "render_viewer_html",
    "select_tier",
    "selected_curve_layer_ids",
]
