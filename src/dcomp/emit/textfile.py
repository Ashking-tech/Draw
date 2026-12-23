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
) -> str:
    """One LaTeX expression per line in draw order, with comment headers."""
    lines = [
        f"# dcomp {__version__} | {len(layers_by_expr)} layers | tier={tier} "
        f"| expressions={len(expressions)}"
    ]
    for expr in expressions:
        layer = layers_by_expr.get(expr.id)
        if layer is not None:
            lines.append(f"# layer {layer.id} {layer.color.hex} area={layer.area:.2f}")
        else:
            lines.append(f"# expression {expr.id} {expr.color}")
        lines.append(expr.latex)
    return "\n".join(lines) + "\n"
