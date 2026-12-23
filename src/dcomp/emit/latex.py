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


def polygon_multi_latex(
    polygons: Sequence[Sequence[tuple[float, float]]], precision: int = 3
) -> str:
    """One polygon expression covering several disjoint outer rings.

    A single ring uses the flat argument form; multiple rings use one point
    list per ring, i.e. ``polygon([(x,y),...],[(x,y),...])``.
    """
    if not polygons:
        raise ValueError("polygon needs at least one ring")
    if len(polygons) == 1:
        return polygon_latex(polygons[0], precision)
    groups: list[str] = []
    for points in polygons:
        if len(points) < 3:
            raise ValueError(f"polygon needs at least 3 points, got {len(points)}")
        body = ",".join(format_point(float(x), float(y), precision) for x, y in points)
        groups.append(f"\\left[{body}\\right]")
    return f"\\operatorname{{polygon}}\\left({','.join(groups)}\\right)"
