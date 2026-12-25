"""Render the human-readable ``graph.txt`` artifact."""

from __future__ import annotations

from dcomp import __version__
from dcomp.emit.base import Expression
from dcomp.ir.model import Layer


def render_graph_text(
    expressions: list[Expression],
    layers_by_expr: dict[str, Layer],
    *,
    tier: str,
    layer_count: int | None = None,
) -> str:
    """One LaTeX expression per line in draw order, with comment headers."""
    count = layer_count if layer_count is not None else len(layers_by_expr)
    lines = [
        f"# dcomp {__version__} | {count} layers | tier={tier} | expressions={len(expressions)}"
    ]
    for expr in expressions:
        layer = layers_by_expr.get(expr.id)
        if layer is not None:
            lines.append(f"# layer {layer.id} {layer.color.hex} area={layer.area:.2f}")
        else:
            lines.append(f"# expression {expr.id} {expr.color}")
        lines.append(expr.latex)
    return "\n".join(lines) + "\n"
