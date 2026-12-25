"""LaTeX primitives and deterministic number formatting for Desmos."""

from __future__ import annotations

from collections.abc import Sequence

from dcomp.ir.curves import cubic_power_basis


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


def _power_poly_latex(coefficients: Sequence[float], precision: int) -> str:
    terms: list[str] = []
    suffixes = ("t^{3}", "t^{2}", "t", "")
    for coefficient, suffix in zip(coefficients, suffixes, strict=True):
        rounded = round(float(coefficient), precision)
        if rounded == 0:
            continue
        magnitude = format_number(abs(rounded), precision)
        if suffix and magnitude == "1":
            body = suffix
        else:
            body = f"{magnitude}{suffix}"
        if not terms:
            terms.append(("-" if rounded < 0 else "") + body)
        else:
            terms.append(("-" if rounded < 0 else "+") + body)
    return "".join(terms) if terms else "0"


def cubic_latex(
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p1: tuple[float, float],
    precision: int = 3,
) -> str:
    """Power-basis parametric cubic restricted to ``0 <= t <= 1``."""
    ax, bx, cx, dx, ay, by, cy, dy = cubic_power_basis(p0, c1, c2, p1)
    x_expr = _power_poly_latex((ax, bx, cx, dx), precision)
    y_expr = _power_poly_latex((ay, by, cy, dy), precision)
    return f"\\left({x_expr},{y_expr}\\right)\\left\\{{0\\le t\\le1\\right\\}}"


def line_as_cubic_latex(
    p0: tuple[float, float],
    p1: tuple[float, float],
    precision: int = 3,
) -> str:
    """Emit a straight segment through the same cubic power-basis template."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    c1 = (x0 + (x1 - x0) / 3.0, y0 + (y1 - y0) / 3.0)
    c2 = (x0 + 2.0 * (x1 - x0) / 3.0, y0 + 2.0 * (y1 - y0) / 3.0)
    return cubic_latex(p0, c1, c2, p1, precision=precision)
