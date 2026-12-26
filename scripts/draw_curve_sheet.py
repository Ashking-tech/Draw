#!/usr/bin/env python3
"""Generate the minimal dcomp diagram: one graph sheet, one cubic Bézier.

Run:

    python scripts/draw_curve_sheet.py
    rsvg-convert -w 1200 out/patent/dcomp_curve_sheet.svg \
        -o out/patent/dcomp_curve_sheet.png
"""

from __future__ import annotations

import base64
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "patent"
FONT_DIR = Path("/tmp/opencode/fonts")
FONT_URLS = {
    "IMFellEnglish-Italic.ttf": "https://fonts.gstatic.com/s/imfellenglish/v14/Ktk3ALSLW8zDe0rthJysWrnLsAzHFaOd.ttf",
    "IMFellEnglish-Regular.ttf": "https://fonts.gstatic.com/s/imfellenglish/v14/Ktk1ALSLW8zDe0rthJysWrnLsAz3Fw.ttf",
}

W, H = 1200, 1200
INK = "#1e1b18"
ACCENT = "#b23a2b"
PAPER = "#ffffff"
FONT = "'IM Fell English', 'Iowan Old Style', Georgia, serif"

# perspective sheet corners: top-left, top-right, bottom-right, bottom-left
TL = (220.0, 210.0)
TR = (930.0, 150.0)
BR = (1060.0, 980.0)
BL = (160.0, 1030.0)

# the single cubic, in graph coordinates (u, v) on the sheet
P0 = (0.18, 0.70)
P1 = (0.30, 0.20)
P2 = (0.72, 0.10)
P3 = (0.84, 0.78)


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


def polygon(points: list[tuple[float, float]], **kw: object) -> str:
    pts = " ".join(f"{f(x)},{f(y)}" for x, y in points)
    kw.setdefault("fill", PAPER)
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.6)
    kw.setdefault("stroke_linejoin", "round")
    return f'<polygon points="{pts}" {attrs(**kw)}/>'


def text(x: float, y: float, s: str, size: float = 20, **kw: object) -> str:
    kw.setdefault("font_family", FONT)
    kw.setdefault("font_size", f(size))
    kw.setdefault("font_style", "italic")
    kw.setdefault("fill", INK)
    return f'<text x="{f(x)}" y="{f(y)}" {attrs(**kw)}>{s}</text>'


def font_bytes(filename: str) -> bytes:
    candidates = [
        FONT_DIR / filename,
        Path.home() / ".local" / "share" / "fonts" / filename,
        Path("/usr/share/fonts/truetype/im-fell-english") / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.read_bytes()
    try:
        FONT_DIR.mkdir(parents=True, exist_ok=True)
        target = FONT_DIR / filename
        urllib.request.urlretrieve(FONT_URLS[filename], target)
        return target.read_bytes()
    except Exception:
        return b""


def defs() -> str:
    italic_b64 = base64.b64encode(font_bytes("IMFellEnglish-Italic.ttf")).decode()
    regular_b64 = base64.b64encode(font_bytes("IMFellEnglish-Regular.ttf")).decode()
    return f"""
<defs>
  <style>
    @font-face {{
      font-family: 'IM Fell English';
      font-style: italic;
      font-weight: 400;
      src: url(data:font/ttf;base64,{italic_b64}) format('truetype');
    }}
    @font-face {{
      font-family: 'IM Fell English';
      font-style: normal;
      font-weight: 400;
      src: url(data:font/ttf;base64,{regular_b64}) format('truetype');
    }}
  </style>
  <pattern id="hatchDense" width="4" height="4" patternUnits="userSpaceOnUse">
    <rect width="4" height="4" fill="{PAPER}"/>
    <path d="M0,4 L4,0" stroke="{INK}" stroke-width="0.65" opacity="0.9"/>
  </pattern>
  <pattern id="hatchDenseM" width="4" height="4" patternUnits="userSpaceOnUse">
    <rect width="4" height="4" fill="{PAPER}"/>
    <path d="M0,0 L4,4" stroke="{INK}" stroke-width="0.65" opacity="0.9"/>
  </pattern>
</defs>
"""


def sheet_point(u: float, v: float) -> tuple[float, float]:
    """Bilinear map from graph coordinates (u, v) to the perspective sheet."""
    tx = TL[0] + u * (TR[0] - TL[0])
    ty = TL[1] + u * (TR[1] - TL[1])
    bx = BL[0] + u * (BR[0] - BL[0])
    by = BL[1] + u * (BR[1] - BL[1])
    return tx + v * (bx - tx), ty + v * (by - ty)


def cubic_point(t: float) -> tuple[float, float]:
    mt = 1.0 - t
    x = mt**3 * P0[0] + 3 * mt**2 * t * P1[0] + 3 * mt * t**2 * P2[0] + t**3 * P3[0]
    y = mt**3 * P0[1] + 3 * mt**2 * t * P1[1] + 3 * mt * t**2 * P2[1] + t**3 * P3[1]
    return x, y


def build_svg() -> str:
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">'
    )
    parts.append('<title id="title">One cubic Bézier on a graph sheet</title>')
    parts.append(
        '<desc id="desc">A tilted graph-paper sheet carrying one bold cubic Bézier curve, '
        "with its two control points and handles.</desc>"
    )
    parts.append(defs())
    parts.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')

    # ---- sheet thickness (right and bottom edges) -------------------------
    parts.append(
        polygon(
            [TR, BR, (BR[0] + 10, BR[1] + 10), (TR[0] + 10, TR[1] + 10)],
            fill="url(#hatchDenseM)",
            stroke_width=1.4,
        )
    )
    parts.append(
        polygon(
            [BL, BR, (BR[0] + 10, BR[1] + 10), (BL[0] + 10, BL[1] + 10)],
            fill="url(#hatchDense)",
            stroke_width=1.4,
        )
    )
    parts.append(polygon([TL, TR, BR, BL], fill=PAPER, stroke_width=2.0))

    # ---- graph-paper grid -------------------------------------------------
    n = 12
    grid = []
    for k in range(1, n):
        u = k / n
        a = sheet_point(u, 0)
        b = sheet_point(u, 1)
        grid.append(f"M {f(a[0])},{f(a[1])} L {f(b[0])},{f(b[1])}")
        a = sheet_point(0, u)
        b = sheet_point(1, u)
        grid.append(f"M {f(a[0])},{f(a[1])} L {f(b[0])},{f(b[1])}")
    parts.append(path(" ".join(grid), stroke_width=0.7, opacity=0.22))

    # slightly darker midlines, like graph axes
    axes = (
        (sheet_point(0.5, 0), sheet_point(0.5, 1)),
        (sheet_point(0, 0.5), sheet_point(1, 0.5)),
    )
    for a, b in axes:
        d = f"M {f(a[0])},{f(a[1])} L {f(b[0])},{f(b[1])}"
        parts.append(path(d, stroke_width=1.0, opacity=0.42))

    # ---- the single cubic Bézier -----------------------------------------
    p0 = sheet_point(*P0)
    p1 = sheet_point(*P1)
    p2 = sheet_point(*P2)
    p3 = sheet_point(*P3)

    # handles
    parts.append(
        path(
            f"M {f(p0[0])},{f(p0[1])} L {f(p1[0])},{f(p1[1])} "
            f"M {f(p3[0])},{f(p3[1])} L {f(p2[0])},{f(p2[1])}",
            stroke_width=1.4,
            stroke_dasharray="7 7",
            opacity=0.65,
        )
    )

    # the curve, sampled in graph coordinates and projected onto the sheet
    samples = [sheet_point(*cubic_point(i / 120)) for i in range(121)]
    d = "M " + " L ".join(f"{f(x)},{f(y)}" for x, y in samples)
    parts.append(path(d, stroke=INK, stroke_width=9.0))

    # control points: white circles on the curve, ink squares off it
    for px, py in (p0, p3):
        parts.append(
            f'<circle cx="{f(px)}" cy="{f(py)}" r="8" fill="{PAPER}" '
            f'stroke="{INK}" stroke-width="2.0"/>'
        )
    for px, py in (p1, p2):
        parts.append(
            f'<rect x="{f(px - 6)}" y="{f(py - 6)}" width="12" height="12" '
            f'fill="{INK}" stroke="{INK}" stroke-width="1.0"/>'
        )

    # ---- small parametric equations, bottom right -------------------------
    parts.append(text(690, 1100, "x(t) = −0.60t³ + 0.90t² + 0.36t + 0.18", 21, fill=ACCENT))
    parts.append(text(690, 1134, "y(t) = 0.38t³ + 1.20t² − 1.50t + 0.70", 21, fill=ACCENT))

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / "dcomp_curve_sheet.svg"
    svg_path.write_text(build_svg(), encoding="utf-8")
    print(svg_path)


if __name__ == "__main__":
    main()
