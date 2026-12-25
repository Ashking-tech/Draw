"""Compatibility re-exports for tier-selection helpers (implementation in ir)."""

from dcomp.ir.selection import (
    CURVE_EXPRESSION_CROSSOVER,
    estimate_curve_segments,
    layer_saliency_rank,
    select_tier,
    selected_curve_layer_ids,
)

__all__ = [
    "CURVE_EXPRESSION_CROSSOVER",
    "estimate_curve_segments",
    "layer_saliency_rank",
    "select_tier",
    "selected_curve_layer_ids",
]
