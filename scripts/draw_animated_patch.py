#!/usr/bin/env python3
"""Generate an animated minimal dcomp plate: one patch, one stroke.

The loop is 8 seconds:
  0.0-0.6  patch border draws in
  0.4-1.8  jagged raster stroke draws in
  1.8-2.4  raster fades as the smooth cubic draws in
  2.4-3.0  control handles and points appear
  3.2-4.8  a vermilion dot travels along the cubic
  4.8-7.0  hold
  7.0-8.0  fade out and restart

Run:

    python scripts/draw_animated_patch.py
    rsvg-convert -w 1000 out/patent/dcomp_animated_patch.svg \
        -o out/patent/dcomp_animated_patch.png
"""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "patent"

W, H = 1000, 1000
INK = "#1e1b18"
ACCENT = "#b23a2b"
PAPER = "#ffffff"

# patch square, centred on the canvas
PX0, PY0, PS = 180.0, 180.0, 640.0
CX, CY = PX0 + PS / 2, PY0 + PS / 2

# a single calligraphic S-stroke, in normalized patch coordinates
P0 = (0.16, 0.74)
P1 = (0.38, 0.18)
P2 = (0.62, 0.82)
P3 = (0.84, 0.26)

DUR = 8.0


def f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def attrs(**kw: object) -> str:
    out = []
    for key, value in kw.items():
        if value is None:
            continue
        key = key.replace("_", "-")
        out.append(f'{key}="{value}"')
    return " ".join(out)


def path(d: str, **kw: object) -> str:
    kw.setdefault("fill", "none")
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.6)
    kw.setdefault("stroke_linecap", "round")
    kw.setdefault("stroke_linejoin", "round")
    return f'<path d="{d}" {attrs(**kw)}/>'


def animated_path(d: str, children: str, **kw: object) -> str:
    kw.setdefault("fill", "none")
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.6)
    kw.setdefault("stroke_linecap", "round")
    kw.setdefault("stroke_linejoin", "round")
    return f'<path d="{d}" {attrs(**kw)}>{children}</path>'


def patch_point(u: float, v: float) -> tuple[float, float]:
    """Map normalized (u, v) into the inner drawing area of the patch."""
    margin = 80.0
    return PX0 + margin + u * (PS - 2 * margin), PY0 + margin + v * (PS - 2 * margin)


def cubic_point(t: float) -> tuple[float, float]:
    mt = 1.0 - t
    x = mt**3 * P0[0] + 3 * mt**2 * t * P1[0] + 3 * mt * t**2 * P2[0] + t**3 * P3[0]
    y = mt**3 * P0[1] + 3 * mt**2 * t * P1[1] + 3 * mt * t**2 * P2[1] + t**3 * P3[1]
    return x, y


def polyline_length(points: list[tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))


def raster_staircase(n: int = 24, grid: float = 16.0) -> list[tuple[float, float]]:
    """Quantize the cubic to a pixel grid and walk it as a staircase."""
    quantized = []
    for i in range(n + 1):
        x, y = patch_point(*cubic_point(i / n))
        quantized.append((round(x / grid) * grid, round(y / grid) * grid))

    stair: list[tuple[float, float]] = [quantized[0]]
    for (x0, y0), (x1, y1) in zip(quantized, quantized[1:], strict=False):
        if x1 != x0:
            stair.append((x1, y0))
        if y1 != y0:
            stair.append((x1, y1))

    deduped: list[tuple[float, float]] = []
    for point in stair:
        if not deduped or point != deduped[-1]:
            deduped.append(point)
    return deduped


def build_svg() -> str:
    p0 = patch_point(*P0)
    p1 = patch_point(*P1)
    p2 = patch_point(*P2)
    p3 = patch_point(*P3)

    curve_d = (
        f"M {f(p0[0])},{f(p0[1])} "
        f"C {f(p1[0])},{f(p1[1])} {f(p2[0])},{f(p2[1])} {f(p3[0])},{f(p3[1])}"
    )
    curve_len = polyline_length([patch_point(*cubic_point(i / 240)) for i in range(241)])

    stair = raster_staircase()
    raster_d = "M " + " L ".join(f"{f(x)},{f(y)}" for x, y in stair)
    raster_len = polyline_length(stair)

    border_d = f"M {f(PX0)},{f(PY0)} H {f(PX0 + PS)} V {f(PY0 + PS)} H {f(PX0)} Z"
    border_len = 4 * PS

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">'
    )
    parts.append('<title id="title">One patch, one stroke</title>')
    parts.append(
        '<desc id="desc">An animated 64 by 64 patch with an 8 pixel overlap margin: a jagged '
        "raster stroke resolves into a smooth cubic Bézier with control points, then a "
        "vermilion dot travels along it.</desc>"
    )
    parts.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')

    # the whole patch is tilted a few degrees, like a plate on a drafting table
    parts.append(f'<g transform="rotate(-4 {f(CX)} {f(CY)})">')

    # ---- patch border and overlap margin ---------------------------------
    parts.append(
        animated_path(
            border_d,
            f'<animate attributeName="stroke-dashoffset" '
            f'values="{f(border_len)};0;0;{f(border_len)}" '
            f'keyTimes="0;0.075;0.975;1" dur="{DUR}s" repeatCount="indefinite"/>',
            stroke_width=2.2,
            stroke_dasharray=f(border_len),
            stroke_dashoffset=f(border_len),
        )
    )

    margin = 80.0
    inner_d = (
        f"M {f(PX0 + margin)},{f(PY0 + margin)} "
        f"H {f(PX0 + PS - margin)} V {f(PY0 + PS - margin)} "
        f"H {f(PX0 + margin)} Z"
    )
    parts.append(
        animated_path(
            inner_d,
            '<animate attributeName="opacity" values="0;0;0.24;0.24;0;0" '
            'keyTimes="0;0.02;0.08;0.875;0.975;1" dur="8s" repeatCount="indefinite"/>',
            stroke_width=1.2,
            stroke_dasharray="9 9",
            opacity=0.24,
        )
    )

    # ---- raster staircase ------------------------------------------------
    parts.append(
        animated_path(
            raster_d,
            f'<animate attributeName="stroke-dashoffset" '
            f'values="{f(raster_len)};{f(raster_len)};0;0;{f(raster_len)}" '
            f'keyTimes="0;0.05;0.225;0.95;1" dur="{DUR}s" repeatCount="indefinite"/>'
            '<animate attributeName="opacity" values="0;0;0.55;0.55;0;0;0" '
            'keyTimes="0;0.05;0.225;0.225;0.3;0.95;1" dur="8s" repeatCount="indefinite"/>',
            stroke_width=6.0,
            stroke_linecap="square",
            stroke_linejoin="miter",
            stroke_dasharray=f(raster_len),
            stroke_dashoffset=f(raster_len),
            opacity=0,
        )
    )

    # ---- smooth cubic Bézier --------------------------------------------
    parts.append(
        animated_path(
            curve_d,
            f'<animate attributeName="stroke-dashoffset" '
            f'values="{f(curve_len)};{f(curve_len)};0;0;{f(curve_len)}" '
            f'keyTimes="0;0.225;0.375;0.95;1" dur="{DUR}s" repeatCount="indefinite"/>'
            '<animate attributeName="opacity" values="0;0;1;1;0;0" '
            'keyTimes="0;0.225;0.226;0.875;0.975;1" dur="8s" repeatCount="indefinite"/>',
            id="curvePath",
            stroke_width=8.0,
            stroke_dasharray=f(curve_len),
            stroke_dashoffset=f(curve_len),
            opacity=0,
        )
    )

    # ---- control handles -------------------------------------------------
    handles_d = (
        f"M {f(p0[0])},{f(p0[1])} L {f(p1[0])},{f(p1[1])} "
        f"M {f(p3[0])},{f(p3[1])} L {f(p2[0])},{f(p2[1])}"
    )
    parts.append(
        animated_path(
            handles_d,
            '<animate attributeName="opacity" values="0;0;0.65;0.65;0;0" '
            'keyTimes="0;0.3;0.375;0.875;0.975;1" dur="8s" repeatCount="indefinite"/>',
            stroke_width=1.5,
            stroke_dasharray="7 7",
            opacity=0,
        )
    )

    # ---- control points --------------------------------------------------
    def pop_group(px: float, py: float, shape: str) -> str:
        return (
            f'<g transform="translate({f(px)},{f(py)})"><g>'
            '<animateTransform attributeName="transform" type="scale" '
            'values="0;0;1.25;1;1;0;0" keyTimes="0;0.3;0.34;0.375;0.875;0.975;1" '
            'dur="8s" repeatCount="indefinite"/>'
            f"{shape}</g></g>"
        )

    for px, py in (p0, p3):
        parts.append(
            pop_group(
                px,
                py,
                f'<circle cx="0" cy="0" r="9" fill="{PAPER}" stroke="{INK}" stroke-width="2.2"/>',
            )
        )
    for px, py in (p1, p2):
        parts.append(
            pop_group(
                px,
                py,
                f'<rect x="-7" y="-7" width="14" height="14" fill="{INK}" '
                f'stroke="{INK}" stroke-width="1"/>',
            )
        )

    # ---- the travelling accent dot --------------------------------------
    parts.append(f'<circle cx="0" cy="0" r="7.5" fill="{ACCENT}" opacity="0">')
    parts.append(
        f'<animateMotion dur="{DUR}s" repeatCount="indefinite" '
        'keyPoints="0;0;1;1" keyTimes="0;0.4;0.6;1" calcMode="linear">'
        '<mpath href="#curvePath"/></animateMotion>'
    )
    parts.append(
        '<animate attributeName="opacity" values="0;0;1;1;0;0" '
        'keyTimes="0;0.395;0.4;0.875;0.975;1" dur="8s" repeatCount="indefinite"/>'
    )
    parts.append("</circle>")

    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / "dcomp_animated_patch.svg"
    svg_path.write_text(build_svg(), encoding="utf-8")
    print(svg_path)


if __name__ == "__main__":
    main()
