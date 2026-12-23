"""Stage 5 — emit: IR -> LaTeX expressions, graph.txt, viewer.html."""

from __future__ import annotations

from dcomp.emit.base import EmitResult, Emitter, Expression
from dcomp.emit.tier_p import TierPEmitter
from dcomp.emit.viewer import render_viewer_html
from dcomp.ir.model import Document


def get_emitter(tier: str, *, precision: int = 3) -> Emitter:
    if tier == "polygon":
        return TierPEmitter(precision=precision)
    raise NotImplementedError(
        f"tier {tier!r} is not implemented in M1; only tier 'polygon' is available"
    )


def emit_document(doc: Document, *, tier: str = "polygon", precision: int = 3) -> EmitResult:
    return get_emitter(tier, precision=precision).emit(doc)


__all__ = [
    "EmitResult",
    "Emitter",
    "Expression",
    "TierPEmitter",
    "emit_document",
    "get_emitter",
    "render_viewer_html",
]
