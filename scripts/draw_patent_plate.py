#!/usr/bin/env python3
"""Generate the dcomp patent plate as a standalone SVG.

The drawing is built from simple drafting primitives (hatched boxes, curved
cylinder hatching, affine paper planes) so the whole plate can be regenerated
from code.  Run:

    python scripts/draw_patent_plate.py
    rsvg-convert -w 1600 out/patent/dcomp_curve_drafting_engine.svg \
        -o out/patent/dcomp_curve_drafting_engine.png
"""

from __future__ import annotations

import base64
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "patent"
FONT_DIR = Path("/tmp/opencode/fonts")
FONT_URLS = {
    "IMFellEnglish-Italic.ttf": "https://fonts.gstatic.com/s/imfellenglish/v14/Ktk3ALSLW8zDe0rthJysWrnLsAzHFaOd.ttf",
    "IMFellEnglish-Regular.ttf": "https://fonts.gstatic.com/s/imfellenglish/v14/Ktk1ALSLW8zDe0rthJysWrnLsAz3Fw.ttf",
}

W, H = 1600, 1100
INK = "#1e1b18"
ACCENT = "#b23a2b"
PAPER = "#ffffff"
FONT = "'IM Fell English', 'Iowan Old Style', Georgia, serif"

_uid = 0


def uid(prefix: str) -> str:
    global _uid
    _uid += 1
    return f"{prefix}{_uid}"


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


def line(x1: float, y1: float, x2: float, y2: float, **kw: object) -> str:
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.0)
    kw.setdefault("stroke_linecap", "round")
    return f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" {attrs(**kw)}/>'


def rect(x: float, y: float, w: float, h: float, **kw: object) -> str:
    kw.setdefault("fill", PAPER)
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.4)
    return f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" {attrs(**kw)}/>'


def polygon(points: list[tuple[float, float]], **kw: object) -> str:
    pts = " ".join(f"{f(x)},{f(y)}" for x, y in points)
    kw.setdefault("fill", PAPER)
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.6)
    kw.setdefault("stroke_linejoin", "round")
    return f'<polygon points="{pts}" {attrs(**kw)}/>'


def ellipse(cx: float, cy: float, rx: float, ry: float, **kw: object) -> str:
    kw.setdefault("fill", PAPER)
    kw.setdefault("stroke", INK)
    kw.setdefault("stroke_width", 1.6)
    return f'<ellipse cx="{f(cx)}" cy="{f(cy)}" rx="{f(rx)}" ry="{f(ry)}" {attrs(**kw)}/>'


def text(
    x: float,
    y: float,
    s: str,
    size: float = 20,
    *,
    italic: bool = True,
    anchor: str = "start",
    fill: str = INK,
    spacing: float | None = None,
    opacity: float | None = None,
    extra: str = "",
) -> str:
    style = "italic" if italic else "normal"
    a = {
        "x": f(x),
        "y": f(y),
        "font_family": FONT,
        "font_size": f(size),
        "font_style": style,
        "text_anchor": anchor,
        "fill": fill,
        "letter_spacing": f(spacing) if spacing is not None else None,
        "opacity": opacity,
    }
    return f'<text {attrs(**a)} {extra}>{s}</text>'


def leader(points: list[tuple[float, float]], *, dot: bool = True) -> str:
    d = "M " + " L ".join(f"{f(x)},{f(y)}" for x, y in points)
    out = [path(d, stroke_width=1.0, opacity=0.82)]
    if dot:
        x, y = points[-1]
        out.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="2.4" fill="{INK}"/>')
    return "".join(out)


# ---------------------------------------------------------------------------
# Hatching and drafting primitives
# ---------------------------------------------------------------------------


def defs(font_italic_b64: str, font_regular_b64: str) -> str:
    return f"""
<defs>
  <style>
    @font-face {{
      font-family: 'IM Fell English';
      font-style: italic;
      font-weight: 400;
      src: url(data:font/ttf;base64,{font_italic_b64}) format('truetype');
    }}
    @font-face {{
      font-family: 'IM Fell English';
      font-style: normal;
      font-weight: 400;
      src: url(data:font/ttf;base64,{font_regular_b64}) format('truetype');
    }}
  </style>

  <pattern id="hatch45" width="6" height="6" patternUnits="userSpaceOnUse">
    <rect width="6" height="6" fill="{PAPER}"/>
    <path d="M0,6 L6,0" stroke="{INK}" stroke-width="0.75" opacity="0.86"/>
  </pattern>
  <pattern id="hatchM45" width="6" height="6" patternUnits="userSpaceOnUse">
    <rect width="6" height="6" fill="{PAPER}"/>
    <path d="M0,0 L6,6" stroke="{INK}" stroke-width="0.75" opacity="0.86"/>
  </pattern>
  <pattern id="hatchDense" width="4" height="4" patternUnits="userSpaceOnUse">
    <rect width="4" height="4" fill="{PAPER}"/>
    <path d="M0,4 L4,0" stroke="{INK}" stroke-width="0.65" opacity="0.9"/>
  </pattern>
  <pattern id="hatchDenseM" width="4" height="4" patternUnits="userSpaceOnUse">
    <rect width="4" height="4" fill="{PAPER}"/>
    <path d="M0,0 L4,4" stroke="{INK}" stroke-width="0.65" opacity="0.9"/>
  </pattern>
  <pattern id="hatchHoriz" width="6" height="4" patternUnits="userSpaceOnUse">
    <rect width="6" height="4" fill="{PAPER}"/>
    <path d="M0,2 L6,2" stroke="{INK}" stroke-width="0.7" opacity="0.82"/>
  </pattern>
  <pattern id="hatchVert" width="4" height="6" patternUnits="userSpaceOnUse">
    <rect width="4" height="6" fill="{PAPER}"/>
    <path d="M2,0 L2,6" stroke="{INK}" stroke-width="0.7" opacity="0.82"/>
  </pattern>
  <pattern id="cross" width="7" height="7" patternUnits="userSpaceOnUse">
    <rect width="7" height="7" fill="{PAPER}"/>
    <path d="M0,7 L7,0 M0,0 L7,7" stroke="{INK}" stroke-width="0.55" opacity="0.8"/>
  </pattern>
  <pattern id="irisHatch" width="5" height="5" patternUnits="userSpaceOnUse">
    <rect width="5" height="5" fill="{PAPER}"/>
    <path d="M0,5 L5,0" stroke="{INK}" stroke-width="0.9" opacity="0.9"/>
  </pattern>
  <pattern id="scanLines" width="8" height="4" patternUnits="userSpaceOnUse">
    <path d="M0,2 L8,2" stroke="{INK}" stroke-width="0.45" opacity="0.55"/>
  </pattern>
  <pattern id="gridFine" width="26" height="26" patternUnits="userSpaceOnUse">
    <path d="M26,0 L0,0 L0,26" fill="none" stroke="{INK}" stroke-width="0.5" opacity="0.45"/>
  </pattern>
  <pattern id="paperHatch" width="5" height="5" patternUnits="userSpaceOnUse">
    <rect width="5" height="5" fill="{PAPER}"/>
    <path d="M0,5 L5,0" stroke="{INK}" stroke-width="0.55" opacity="0.8"/>
  </pattern>

  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5"
          markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M 0,0 L 10,5 L 0,10 Z" fill="{INK}"/>
  </marker>
</defs>
"""


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    d: float = 8,
    *,
    front: str = "hatch45",
    top: str = "hatchHoriz",
    side: str = "hatchDenseM",
    sw: float = 1.6,
) -> str:
    """A small axonometric block: front, top and right faces, each hatched."""
    dx, dy = d * 0.7, -d * 0.7
    front_pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top_pts = [(x, y), (x + dx, y + dy), (x + w + dx, y + dy), (x + w, y)]
    side_pts = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    return "".join(
        [
            polygon(front_pts, fill=f"url(#{front})", stroke_width=sw),
            polygon(top_pts, fill=f"url(#{top})", stroke_width=sw),
            polygon(side_pts, fill=f"url(#{side})", stroke_width=sw),
        ]
    )


def curved_hatch(cx: float, cy: float, rx: float, ry: float, h: float, clip_id: str) -> str:
    """Curved hatching for a vertical cylinder; denser toward the right edge."""
    lines: list[str] = []
    dx = -rx * 0.92
    while dx < rx * 0.92:
        t = (dx + rx * 0.92) / (1.84 * rx)
        spacing = 7.6 - 4.2 * t
        yy = math.sqrt(max(0.0, 1.0 - (dx / rx) ** 2))
        y0 = cy + ry * yy
        y1 = cy + h + ry * yy
        bow = dx * 0.10
        lines.append(
            f"M {f(cx + dx)},{f(y0)} "
            f"C {f(cx + dx + bow)},{f(y0 + (y1 - y0) * 0.33)} "
            f"{f(cx + dx + bow)},{f(y0 + (y1 - y0) * 0.66)} "
            f"{f(cx + dx)},{f(y1)}"
        )
        dx += spacing
    return (
        f'<g clip-path="url(#{clip_id})">'
        + path(" ".join(lines), stroke_width=0.72, opacity=0.88)
        + "</g>"
    )


def cylinder(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    h: float,
    *,
    top_grid: int | None = None,
    accent_cell: tuple[int, int] | None = None,
    grid_slope: float = -0.28,
    sw: float = 1.8,
) -> str:
    """A vertical cylinder with curved side hatching and an optional top grid."""
    side_clip = uid("sideClip")
    top_clip = uid("topClip")
    side_d = (
        f"M {f(cx - rx)},{f(cy)} L {f(cx - rx)},{f(cy + h)} "
        f"A {f(rx)},{f(ry)} 0 0 0 {f(cx + rx)},{f(cy + h)} "
        f"L {f(cx + rx)},{f(cy)} "
        f"A {f(rx)},{f(ry)} 0 0 1 {f(cx - rx)},{f(cy)} Z"
    )
    out = [
        f'<clipPath id="{side_clip}"><path d="{side_d}"/></clipPath>',
        f'<clipPath id="{top_clip}"><ellipse cx="{f(cx)}" cy="{f(cy)}" '
        f'rx="{f(rx)}" ry="{f(ry)}"/></clipPath>',
        f'<path d="{side_d}" fill="{PAPER}"/>',
        curved_hatch(cx, cy, rx, ry, h, side_clip),
        path(side_d, stroke_width=sw),
        ellipse(cx, cy, rx, ry, fill=PAPER, stroke_width=sw),
    ]

    if top_grid:
        n = top_grid
        grid_lines: list[str] = []
        for k in range(-n + 1, n):
            # near-vertical family
            gx = cx + k * rx / n
            grid_lines.append(f"M {f(gx)},{f(cy - ry)} L {f(gx)},{f(cy + ry)}")
            # oblique family
            gy = cy + k * ry / n
            grid_lines.append(
                f"M {f(cx - rx)},{f(gy + grid_slope * (-rx))} "
                f"L {f(cx + rx)},{f(gy + grid_slope * rx)}"
            )
        out.append(
            f'<g clip-path="url(#{top_clip})">'
            + path(" ".join(grid_lines), stroke_width=0.95, opacity=0.82)
            + "</g>"
        )
        out.append(ellipse(cx, cy, rx, ry, fill="none", stroke_width=sw))
        if accent_cell is not None:
            kx, ky = accent_cell
            x0 = cx + kx * rx / n
            x1 = cx + (kx + 1) * rx / n
            pts = []
            for xx, kk in ((x0, ky), (x1, ky), (x1, ky + 1), (x0, ky + 1)):
                pts.append((xx, cy + kk * ry / n + grid_slope * (xx - cx)))
            out.append(
                polygon(pts, fill="none", stroke=ACCENT, stroke_width=2.2, stroke_linejoin="round")
            )
    return "".join(out)


# ---------------------------------------------------------------------------
# The eye: one original anime-style eye, reused as raster, line map and vector
# ---------------------------------------------------------------------------

UPPER_1 = "M -112,12 C -82,-48 -30,-72 18,-58"
UPPER_2 = "C 58,-46 90,-12 114,18"
LOWER = "C 96,32 68,46 28,56 C -20,68 -78,52 -112,12"
EYE_CLOSED = f"{UPPER_1} {UPPER_2} {LOWER} Z"
ACCENT_POINTS = [(-112, 12), (-82, -48), (-30, -72), (18, -58)]


def eye(mode: str = "vector", *, controls: bool = False) -> str:
    """Return the eye in local coordinates, centred on (0, 0).

    mode: 'source' (raster-ish), 'linemap' (slightly broken), 'vector', 'graph'.
    """
    accent = ACCENT
    if mode == "source":
        lid_w, lower_w, brow_w = 4.8, 3.8, 5.2
        dash = None
    elif mode == "linemap":
        lid_w, lower_w, brow_w = 3.0, 2.6, 3.6
        dash = "46 2.5 18 1.8"
    else:
        lid_w, lower_w, brow_w = 4.2, 3.2, 4.6
        dash = None

    clip_id = uid("eyeClip")
    iris_clip = uid("irisClip")
    out: list[str] = [
        f'<clipPath id="{clip_id}"><path d="{EYE_CLOSED}"/></clipPath>',
        f'<clipPath id="{iris_clip}"><ellipse cx="8" cy="2" rx="38" ry="46"/></clipPath>',
    ]

    # eyebrow and crease
    out.append(
        path(
            "M -96,-96 C -48,-116 26,-116 90,-90",
            stroke_width=brow_w,
            stroke_dasharray=dash,
        )
    )
    out.append(path("M -72,-64 C -32,-90 22,-90 64,-70", stroke_width=1.2, opacity=0.85))

    # iris, clipped to the eye opening
    out.append(f'<g clip-path="url(#{clip_id})">')
    out.append(ellipse(8, 2, 38, 46, fill=PAPER, stroke_width=2.2))
    out.append(f'<g clip-path="url(#{iris_clip})">')
    out.append('<rect x="-32" y="-46" width="80" height="96" fill="url(#irisHatch)"/>')
    out.append("</g>")
    out.append(ellipse(8, 2, 38, 46, fill="none", stroke_width=2.2))
    out.append(ellipse(8, 2, 30, 38, fill="none", stroke_width=1.0, opacity=0.8))
    out.append(ellipse(8, 2, 15, 23, fill=INK, stroke=INK, stroke_width=1.0))
    out.append(ellipse(-8, -18, 10, 10, fill=PAPER, stroke=INK, stroke_width=1.6))
    out.append(ellipse(20, 18, 4, 4, fill=PAPER, stroke=INK, stroke_width=1.0))
    if mode == "source":
        out.append(
            '<rect x="-120" y="-80" width="250" height="160" '
            'fill="url(#scanLines)" opacity="0.55"/>'
        )
    out.append("</g>")

    # upper lid: first cubic is the accent stroke, second is ink
    out.append(
        path(
            UPPER_1,
            stroke=accent,
            stroke_width=lid_w,
            stroke_dasharray=dash,
        )
    )
    out.append(path(UPPER_2, stroke_width=lid_w, stroke_dasharray=dash))
    out.append(path(LOWER, stroke_width=lower_w, stroke_dasharray=dash))

    # a faint offset duplicate on the raster source, to suggest sampled pixels
    if mode == "source":
        out.append(
            path(
                "M -108,15 C -78,-43 -28,-66 18,-53 C 58,-41 88,-8 111,21",
                stroke_width=1.1,
                opacity=0.38,
            )
        )
        out.append(
            path(
                "M -108,15 C -74,53 -18,69 28,58 C 68,48 94,34 111,21",
                stroke_width=1.0,
                opacity=0.32,
            )
        )

    # outer lashes
    for d in ("M 114,18 L 128,28", "M 108,8 L 124,10", "M 100,-2 L 114,-8"):
        out.append(path(d, stroke_width=max(2.0, lid_w * 0.72), stroke_dasharray=dash))

    if controls:
        p0, p1, p2, p3 = ACCENT_POINTS
        out.append(
            path(
                f"M {p0[0]},{p0[1]} L {p1[0]},{p1[1]} M {p3[0]},{p3[1]} L {p2[0]},{p2[1]}",
                stroke_width=1.0,
                stroke_dasharray="3 3",
                opacity=0.8,
            )
        )
        for px, py in ACCENT_POINTS:
            out.append(
                f'<circle cx="{px}" cy="{py}" r="3.3" fill="{PAPER}" '
                f'stroke="{INK}" stroke-width="1.25"/>'
            )
        labels = [(-128, 30, "P0"), (-102, -58, "P1"), (-30, -88, "P2"), (27, -72, "P3")]
        for lx, ly, lab in labels:
            out.append(
                text(
                    lx,
                    ly,
                    lab,
                    13.0,
                    fill=INK,
                    extra=(
                        'paint-order="stroke" stroke="#ffffff" '
                        'stroke-width="3" stroke-linejoin="round"'
                    ),
                )
            )
    return "".join(out)


# ---------------------------------------------------------------------------
# Plate assembly
# ---------------------------------------------------------------------------


def font_bytes(filename: str) -> bytes:
    """Find the font locally, or fetch it once so the SVG can embed it."""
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
        # The SVG still renders with the serif fallback if the font is unavailable.
        return b""


def build_svg() -> str:
    italic_b64 = base64.b64encode(font_bytes("IMFellEnglish-Italic.ttf")).decode()
    regular_b64 = base64.b64encode(font_bytes("IMFellEnglish-Regular.ttf")).decode()

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">'
    )
    parts.append('<title id="title">The Curve-Drafting Engine</title>')
    parts.append(
        '<desc id="desc">A patent-style plate of the dcomp pipeline: a raster line-art plate '
        "feeds a 64 by 64 patch drum, a ten-query transformer drafting head, "
        "and a Desmos graph sheet.</desc>"
    )
    parts.append(defs(italic_b64, regular_b64))
    parts.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')

    # ---- header -----------------------------------------------------------
    parts.append(text(90, 72, "PLATE 64 / 10", 15, spacing=3.2))
    parts.append(text(90, 128, "The Curve-Drafting Engine", 50))
    parts.append(
        text(
            92,
            160,
            "A machine for reducing a raster line-art plate to cubic Bézier strokes upon a Desmos graph.",
            19,
        )
    )
    parts.append(line(90, 184, 1510, 184, stroke_width=1.0, opacity=0.55))
    parts.append(line(90, 188, 1510, 188, stroke_width=0.5, opacity=0.35))
    parts.append(text(1510, 100, "Fig. 1.", 30, anchor="end"))
    parts.append(text(1510, 128, "DCOMP · DESMOS COMPILER", 14, anchor="end", spacing=2.2))

    # ---- gantry posts (behind the paper web) ------------------------------
    parts.append(box(520, 312, 20, 448, 8, front="hatch45", top="hatchHoriz", side="hatchDenseM"))
    parts.append(box(1110, 312, 20, 448, 8, front="hatch45", top="hatchHoriz", side="hatchDenseM"))

    # ---- feed stack under the left end of the web -------------------------
    slope = -30.0 / 1140.0
    for i in (3, 2, 1):
        x0 = 110 - i * 8
        x1 = 360 - i * 8
        yt0 = 500 + i * 8
        yt1 = yt0 + slope * (x1 - x0)
        yb0 = 760 + i * 8
        yb1 = yb0 + slope * (x1 - x0)
        parts.append(
            polygon(
                [(x0, yt0), (x1, yt1), (x1, yb1), (x0, yb0)],
                fill=PAPER,
                stroke_width=1.4,
            )
        )
        parts.append(
            polygon(
                [(x0, yb0), (x1, yb1), (x1, yb1 + 5), (x0, yb0 + 5)],
                fill="url(#hatchDense)",
                stroke_width=1.2,
            )
        )
        parts.append(
            polygon(
                [(x0, yt0), (x0, yb0), (x0 - 5, yb0 + 5), (x0 - 5, yt0 + 5)],
                fill="url(#hatchDenseM)",
                stroke_width=1.2,
            )
        )

    # ---- the paper web ----------------------------------------------------
    strip_top = [(110, 500), (1250, 470), (1250, 730), (110, 760)]
    parts.append(
        polygon(
            [(110, 760), (1250, 730), (1250, 740), (110, 770)],
            fill="url(#hatchDense)",
            stroke_width=1.4,
        )
    )
    parts.append(
        polygon(
            [(110, 500), (110, 760), (102, 768), (102, 508)],
            fill="url(#hatchDenseM)",
            stroke_width=1.4,
        )
    )
    parts.append(polygon(strip_top, fill=PAPER, stroke_width=1.8))

    strip_clip = uid("stripClip")
    parts.append(
        f'<clipPath id="{strip_clip}"><polygon points="'
        + " ".join(f"{x},{y}" for x, y in strip_top)
        + '"/></clipPath>'
    )
    parts.append(f'<g clip-path="url(#{strip_clip})">')
    parts.append('<g transform="matrix(1,-0.02631579,0,1,110,500)">')

    # source plate: raster eye
    parts.append('<g transform="translate(270,130) scale(0.92)">')
    parts.append(eye("source"))
    parts.append("</g>")

    # line map: slightly broken eye, plus the 64x64 patch grid
    parts.append('<g transform="translate(650,130) scale(0.92)">')
    parts.append(eye("linemap"))
    parts.append("</g>")

    grid_lines = []
    for k in range(5):
        gx = 540 + k * 56
        grid_lines.append(f"M {gx},40 L {gx},220")
    for k in range(4):
        gy = 40 + k * 56
        grid_lines.append(f"M 540,{gy} L 780,{gy}")
    parts.append(path(" ".join(grid_lines), stroke_width=0.75, opacity=0.42, stroke_dasharray="4 3"))
    parts.append(
        rect(652, 96, 64, 64, fill="none", stroke=ACCENT, stroke_width=2.4, rx=0.5)
    )

    # vector eye: clean cubics, control points on the accent stroke
    parts.append('<g transform="translate(1025,130) scale(0.92)">')
    parts.append(eye("vector", controls=True))
    parts.append("</g>")
    parts.append("</g></g>")

    # ---- gantry beam ------------------------------------------------------
    parts.append(box(510, 285, 630, 27, 12, front="hatch45", top="hatchHoriz", side="hatchDenseM"))
    parts.append(rect(760, 291, 130, 15, fill=PAPER, stroke_width=0.8))
    parts.append(text(825, 303, "DCOMP · 64 × 10", 10.5, anchor="middle", spacing=1.4))

    # ---- B: XDoG line-extractor lens --------------------------------------
    # rays from the lens to the web
    for x0 in (556, 580, 604):
        parts.append(
            path(
                f"M {x0},458 L 580,489",
                stroke_width=0.9,
                stroke_dasharray="3 3",
                opacity=0.55,
            )
        )
    parts.append(ellipse(580, 489, 16, 4.5, fill="none", stroke_width=0.9, opacity=0.55))
    # collar, barrel, hood, glass
    parts.append(cylinder(580, 312, 28, 9, 14, sw=1.6))
    parts.append(cylinder(580, 326, 42, 14, 104, sw=1.8))
    parts.append(ellipse(580, 380, 42, 14, fill="none", stroke_width=1.1, opacity=0.8))
    parts.append(ellipse(580, 384, 42, 14, fill="none", stroke_width=0.8, opacity=0.55))
    parts.append(cylinder(580, 430, 58, 19, 28, sw=1.8))
    parts.append(ellipse(580, 458, 58, 19, fill=PAPER, stroke_width=1.8))
    parts.append(ellipse(580, 458, 44, 14, fill=PAPER, stroke_width=1.1))
    parts.append(path("M 548,455 C 562,447 578,446 592,450", stroke_width=1.0, opacity=0.7))
    parts.append(path("M 558,464 C 572,459 588,459 602,463", stroke_width=0.8, opacity=0.55))

    # ---- C: 64x64 patch drum ----------------------------------------------
    parts.append(cylinder(760, 312, 8, 3, 28, sw=1.4))
    parts.append(
        cylinder(
            760,
            340,
            84,
            28,
            92,
            top_grid=5,
            accent_cell=(1, -1),
            grid_slope=-0.28,
            sw=1.8,
        )
    )

    # ---- D: ten-query transformer drafting head ---------------------------
    # four thin transformer plates
    for i in (3, 2, 1, 0):
        parts.append(
            box(
                990,
                312 + i * 7,
                100,
                4,
                5,
                front="hatchHoriz",
                top="hatch45",
                side="hatchDenseM",
                sw=1.2,
            )
        )
    # carriage
    parts.append(box(975, 340, 130, 46, 10, front="hatch45", top="hatchHoriz", side="hatchDenseM"))
    # ten pen barrels and nibs
    pen_xs = [990 + i * (80 / 9) for i in range(10)]
    active = 5
    for i, px in enumerate(pen_xs):
        if i == active:
            continue
        parts.append(cylinder(px, 386, 3.2, 1.6, 42, sw=1.1))
        parts.append(
            polygon(
                [(px - 3.0, 428), (px + 3.0, 428), (px, 474)],
                fill=PAPER,
                stroke_width=1.1,
            )
        )
        parts.append(f'<circle cx="{f(px)}" cy="363" r="2.2" fill="{PAPER}" stroke="{INK}" stroke-width="1.0"/>')
    # active pen, drawn last and in the accent colour
    ax = pen_xs[active]
    parts.append(
        cylinder(ax, 386, 3.4, 1.7, 42, sw=1.3).replace(f'stroke="{INK}"', f'stroke="{ACCENT}"')
    )
    parts.append(
        polygon(
            [(ax - 3.2, 428), (ax + 3.2, 428), (ax, 474)],
            fill=ACCENT,
            stroke=ACCENT,
            stroke_width=1.2,
        )
    )
    parts.append(f'<circle cx="{f(ax)}" cy="363" r="2.4" fill="{ACCENT}" stroke="{ACCENT}" stroke-width="1.0"/>')
    parts.append(line(ax, 474, ax, 479, stroke=ACCENT, stroke_width=2.0))

    # ---- F: graph sheet on its board --------------------------------------
    # base block
    parts.append(box(1275, 720, 290, 20, 10, front="hatch45", top="hatchHoriz", side="hatchDenseM"))
    # backing board
    parts.append(
        polygon(
            [(1298, 278), (1558, 258), (1558, 708), (1298, 728)],
            fill="url(#hatch45)",
            stroke_width=1.4,
        )
    )
    # sheet thickness
    parts.append(
        polygon(
            [(1550, 250), (1550, 700), (1558, 708), (1558, 258)],
            fill="url(#hatchDenseM)",
            stroke_width=1.3,
        )
    )
    parts.append(
        polygon(
            [(1290, 720), (1550, 700), (1558, 708), (1298, 728)],
            fill="url(#hatchDense)",
            stroke_width=1.3,
        )
    )
    sheet = [(1290, 270), (1550, 250), (1550, 700), (1290, 720)]
    parts.append(polygon(sheet, fill=PAPER, stroke_width=1.8))

    sheet_clip = uid("sheetClip")
    parts.append(
        f'<clipPath id="{sheet_clip}"><polygon points="'
        + " ".join(f"{x},{y}" for x, y in sheet)
        + '"/></clipPath>'
    )
    parts.append(f'<g clip-path="url(#{sheet_clip})">')
    parts.append('<g transform="matrix(1,-0.07692308,0,1,1290,270)">')
    parts.append(f'<rect x="0" y="0" width="260" height="450" fill="url(#gridFine)" opacity="0.75"/>')

    # axes
    parts.append(
        path(
            "M 52,410 L 52,55 M 28,360 L 238,360",
            stroke_width=1.2,
            marker_end="url(#arrow)",
        )
    )
    for k in range(-6, 8):
        tx = 52 + k * 26
        if 28 < tx < 238:
            parts.append(line(tx, 357, tx, 363, stroke_width=0.9))
    for k in range(-11, 2):
        ty = 360 + k * 26
        if 55 < ty < 410:
            parts.append(line(49, ty, 55, ty, stroke_width=0.9))
    parts.append(text(244, 365, "x", 15))
    parts.append(text(52, 46, "y", 15, anchor="middle"))
    parts.append(text(41, 377, "0", 13, anchor="end"))

    # the plotted eye
    parts.append('<g transform="translate(146,200) scale(0.82)">')
    parts.append(eye("graph", controls=True))
    parts.append("</g>")

    # a small expression list, in the manner of a Desmos sidebar
    knockout = 'paint-order="stroke" stroke="#ffffff" stroke-width="3.2" stroke-linejoin="round"'
    parts.append(text(96, 390, "x(t) = (1−t)³x₀ + …", 11, extra=knockout))
    parts.append(text(96, 406, "y(t) = (1−t)³y₀ + …", 11, extra=knockout))
    parts.append(text(96, 422, "0 ≤ t ≤ 1", 11, extra=knockout))
    parts.append(text(96, 438, "one cubic per expression", 10, extra=knockout))
    parts.append("</g></g>")

    # ---- emit arrow from web to graph sheet -------------------------------
    parts.append(
        path(
            "M 1252,610 C 1272,610 1284,650 1284,690",
            stroke_width=1.5,
            marker_end="url(#arrow)",
        )
    )

    # ---- labels and leaders ----------------------------------------------
    # top row
    parts.append(text(120, 222, "A — Source plate", 21))
    parts.append(text(120, 248, "raster line art", 16, opacity=0.82))
    parts.append(leader([(120, 234), (250, 234), (330, 560)]))

    parts.append(text(390, 222, "B — Line extractor", 21))
    parts.append(text(390, 248, "XDoG edge map", 16, opacity=0.82))
    parts.append(leader([(390, 234), (520, 234), (555, 350)]))

    parts.append(text(660, 222, "C — Patch drum", 21))
    parts.append(text(660, 248, "64 × 64 · stride 56", 16, opacity=0.82))
    parts.append(leader([(660, 234), (735, 234), (760, 330)]))

    parts.append(text(960, 222, "D — Ten-query head", 21))
    parts.append(text(960, 248, "4 layers · 10 cubic queries", 16, opacity=0.82))
    parts.append(leader([(960, 234), (1020, 234), (1040, 320)]))

    parts.append(text(1360, 222, "F — Graph sheet", 21))
    parts.append(text(1360, 248, "Desmos plot", 16, opacity=0.82))
    parts.append(leader([(1360, 234), (1420, 234), (1420, 270)]))

    # lower row
    parts.append(text(690, 830, "64 × 64 patch", 21))
    parts.append(text(690, 856, "8 px overlap", 16, opacity=0.82))
    parts.append(leader([(690, 842), (760, 842), (794, 610)]))

    parts.append(text(1150, 830, "E — Emit", 21))
    parts.append(text(1150, 856, "one expression per stroke", 16, opacity=0.82))
    parts.append(leader([(1150, 842), (1235, 842), (1275, 690)]))

    parts.append(text(1370, 830, "cubic Bézier", 21))
    parts.append(text(1370, 856, "P0 … P3 control points", 16, opacity=0.82))
    parts.append(leader([(1370, 842), (1344, 476)]))

    # ---- footer -----------------------------------------------------------
    parts.append(line(420, 960, 1180, 960, stroke_width=0.9, opacity=0.5))
    parts.append(
        text(
            800,
            1008,
            "B(t) = (1 − t)³ P₀ + 3(1 − t)² t P₁ + 3(1 − t) t² P₂ + t³ P₃,   0 ≤ t ≤ 1",
            25,
            anchor="middle",
        )
    )
    parts.append(
        text(
            800,
            1044,
            "Fig. 1 — image → line map → 64 × 64 patches → ten cubic queries → merged strokes → Desmos graph",
            16,
            anchor="middle",
            opacity=0.8,
        )
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / "dcomp_curve_drafting_engine.svg"
    svg_path.write_text(build_svg(), encoding="utf-8")
    print(svg_path)


if __name__ == "__main__":
    main()
