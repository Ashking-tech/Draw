"""LaTeX primitives and deterministic number formatting for Desmos."""

from __future__ import annotations

from collections.abc import Sequence


def format_number(value: float, precision: int = 3) -> str:
    """Format a graph coordinate for LaTeX: rounded, no ``-0``, no exponent."""
    rounded = round(float(value), precision)
    if rounded == 0:
        rounded = 0.0
    text = f"{rounded:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def format_point(x: float, y: float, precision: int = 3) -> str:
    return f"\\left({format_number(x, precision)},{format_number(y, precision)}\\right)"


def polygon_latex(points: Sequence[tuple[float, float]], precision: int = 3) -> str:
    """Build ``\\operatorname{polygon}\\left(\\left(x,y\\right),...\\right)``."""
    if len(points) < 3:
        raise ValueError(f"polygon needs at least 3 points, got {len(points)}")
    body = ",".join(format_point(float(x), float(y), precision) for x, y in points)
    return f"\\operatorname{{polygon}}\\left({body}\\right)"
