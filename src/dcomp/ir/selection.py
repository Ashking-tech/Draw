"""Tier-selection helpers shared by emitters, self-render and reports."""

from __future__ import annotations

from dcomp.ir.model import Document, Layer

# E7-lite measured PL vs C on the 8-image non-outlier corpus subset: PL
# matched or beat C on SSIM for every image while emitting fewer expressions.
# Automatic C selection is therefore disabled (crossover <= 0); C remains an
# explicit tier option.  This is legacy fill-mode tuning; see docs/GOAL.md.
CURVE_EXPRESSION_CROSSOVER = 0


def layer_saliency_rank(layer: Layer) -> tuple[float, float, str]:
    """Deterministic top-N ordering: saliency desc, area desc, id asc."""
    return (-float(layer.saliency), -float(layer.area), layer.id)


def selected_curve_layer_ids(
    doc: Document,
    *,
    tier: str,
    top_layers: int | None = None,
) -> set[str]:
    """Layer ids whose outer outlines get true cubic expressions."""
    if tier == "curve":
        return {layer.id for layer in doc.layers}
    if tier not in ("pl", "polyline"):
        return set()
    if top_layers is None:
        raw = doc.metadata.config.get("pl_top_layers", 4)
        try:
            top_layers = max(1, int(raw))
        except (TypeError, ValueError):
            top_layers = 4
    ranked = sorted(doc.layers, key=layer_saliency_rank)
    return {layer.id for layer in ranked[: max(1, top_layers)]}


def estimate_curve_segments(doc: Document, *, top_layers: int | None = None) -> int:
    """Estimate outline segment count for tier C or PL selection."""
    selected = selected_curve_layer_ids(doc, tier="pl", top_layers=top_layers)
    total = 0
    for layer in doc.layers:
        if layer.id not in selected:
            continue
        for ring in layer.rings:
            if ring.role == "outer":
                total += len(ring.segments)
    return total


def select_tier(
    layer_count: int,
    estimated_segments: int,
    *,
    budget_hint: str = "balanced",
    expression_cap: int = 5000,
    crossover: int = CURVE_EXPRESSION_CROSSOVER,
) -> str:
    """Legacy fill-mode heuristic from E7.

    - ``budget_hint == "minimal"`` always uses tier P.
    - By default (``crossover=0``) any non-minimal request uses tier PL:
      E7-lite showed PL matched or beat C's SSIM at lower expression cost on
      every tested image.
    - A caller with an explicit positive ``crossover`` can still opt into C
      when the full cubic estimate stays under both limits.
    """
    if budget_hint == "minimal":
        return "polygon"
    full_estimate = int(layer_count) + int(estimated_segments)
    if crossover > 0 and full_estimate <= min(int(crossover), int(expression_cap)):
        return "curve"
    return "pl"
