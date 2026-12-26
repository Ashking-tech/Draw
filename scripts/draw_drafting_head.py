#!/usr/bin/env python3
"""Generate a minimal patent-style plate: one ten-query drafting head.

The head is a single cutaway object.  It draws one cubic Bézier on a graph
sheet; the 64x64 patch and the ten query ports are visible inside the object.
Run:

    python scripts/draw_drafting_head.py
    rsvg-convert -w 1200 out/patent/dcomp_drafting_head.svg \
        -o out/patent/dcomp_drafting_head.png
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

W, H = 1200, 1200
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


def leader(points: list[tuple[float, float]]) -> str:
    d = "M " + " L ".join(f"{f(x)},{f(y)}" for x, y in points)
    x, y = points[-1]
    dot = f'<circle cx="{f(x)}" cy="{f(y)}" r="2.6" fill="{INK}"/>'
    return path(d, stroke_width=1.0, opacity=0.82) + dot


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
  <pattern id="paperHatch" width="5" height="5" patternUnits="userSpaceOnUse">
    <rect width="5" height="5" fill="{PAPER}"/>
    <path d="M0,5 L5,0" stroke="{INK}" stroke-width="0.55" opacity="0.8"/>
  </pattern>
</defs>
"""


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    d: float = 5,
    *,
    front: str = "hatchHoriz",
    top: str = "hatch45",
    side: str = "hatchDenseM",
    sw: float = 1.2,
) -> str:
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
    lines: list[str] = []
    dx = -rx * 0.92
    while dx < rx * 0.92:
        t = (dx + rx * 0.92) / (1.84 * rx)
        spacing = 8.0 - 4.4 * t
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


def cylinder(cx: float, cy: float, rx: float, ry: float, h: float, *, sw: float = 1.8) -> str:
    side_clip = uid("sideClip")
    side_d = (
        f"M {f(cx - rx)},{f(cy)} L {f(cx - rx)},{f(cy + h)} "
        f"A {f(rx)},{f(ry)} 0 0 0 {f(cx + rx)},{f(cy + h)} "
        f"L {f(cx + rx)},{f(cy)} "
        f"A {f(rx)},{f(ry)} 0 0 1 {f(cx - rx)},{f(cy)} Z"
    )
    return "".join(
        [
            f'<clipPath id="{side_clip}"><path d="{side_d}"/></clipPath>',
            f'<path d="{side_d}" fill="{PAPER}"/>',
            curved_hatch(cx, cy, rx, ry, h, side_clip),
            path(side_d, stroke_width=sw),
            ellipse(cx, cy, rx, ry, fill=PAPER, stroke_width=sw),
        ]
    )


def build_svg() -> str:
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">'
    )
    parts.append('<title id="title">The Ten-Query Drafting Head</title>')
    parts.append(
        '<desc id="desc">A single cutaway drafting head with a 64 by 64 patch grid and ten query '
        "ports, drawing one cubic Bézier curve on a graph sheet.</desc>"
    )
    parts.append(defs())
    parts.append(f'<rect width="{W}" height="{H}" fill="{PAPER}"/>')

    # ---- minimal header ---------------------------------------------------
    parts.append(text(80, 82, "Fig. 1.", 24))
    parts.append(line(80, 96, 152, 96, stroke_width=0.8, opacity=0.5))

    # lift the object and sheet slightly so the plate sits optically centred
    parts.append('<g transform="translate(0,-50)">')

    # ---- graph sheet ------------------------------------------------------
    # backing board, sheet thickness, then the white top face
    parts.append(
        polygon(
            [(218, 798), (998, 738), (1058, 978), (278, 1038)],
            fill="url(#paperHatch)",
            stroke_width=1.3,
        )
    )
    parts.append(
        polygon(
            [(990, 730), (1050, 970), (1058, 978), (998, 738)],
            fill="url(#hatchDenseM)",
            stroke_width=1.3,
        )
    )
    parts.append(
        polygon(
            [(270, 1030), (1050, 970), (1058, 978), (278, 1038)],
            fill="url(#hatchDense)",
            stroke_width=1.3,
        )
    )
    sheet = [(210, 790), (990, 730), (1050, 970), (270, 1030)]
    parts.append(polygon(sheet, fill=PAPER, stroke_width=1.9))

    sheet_clip = uid("sheetClip")
    parts.append(
        f'<clipPath id="{sheet_clip}"><polygon points="'
        + " ".join(f"{x},{y}" for x, y in sheet)
        + '"/></clipPath>'
    )
    parts.append(f'<g clip-path="url(#{sheet_clip})">')
    # local sheet coordinates: u along the top edge, v down the sheet
    parts.append('<g transform="matrix(1,-0.07692308,0.25,1,210,790)">')

    # faint graph-paper grid
    grid_lines = []
    for u in range(0, 781, 60):
        grid_lines.append(f"M {u},0 L {u},240")
    for v in range(0, 241, 60):
        grid_lines.append(f"M 0,{v} L 780,{v}")
    parts.append(path(" ".join(grid_lines), stroke_width=0.7, opacity=0.24))

    # one cubic Bézier, with its control polygon; the midpoint is the nib contact
    p0, p1, p2, p3 = (120, 150), (240, 10), (481.33, 147.33), (660, 90)
    parts.append(
        path(
            f"M {p0[0]},{p0[1]} L {p1[0]},{p1[1]} M {p3[0]},{p3[1]} L {p2[0]},{p2[1]}",
            stroke_width=1.2,
            stroke_dasharray="5 5",
            opacity=0.75,
        )
    )
    parts.append(
        path(
            f"M {p0[0]},{p0[1]} C {p1[0]},{p1[1]} {p2[0]},{p2[1]} {p3[0]},{p3[1]}",
            stroke=ACCENT,
            stroke_width=4.8,
        )
    )
    for px, py in (p0, p1, p2, p3):
        parts.append(
            f'<circle cx="{px}" cy="{py}" r="5.2" fill="{PAPER}" '
            f'stroke="{INK}" stroke-width="1.6"/>'
        )
    parts.append("</g></g>")

    # ---- the single object: a ten-query drafting head ---------------------
    # local origin is the nib tip; the head leans 18 degrees to the right
    parts.append('<g transform="translate(600,850) rotate(18)">')

    # main barrel
    parts.append(cylinder(0, -470, 70, 22, 340, sw=2.0))
    # a reinforcing band below the cutaway
    parts.append(ellipse(0, -250, 70, 22, fill="none", stroke_width=1.2, opacity=0.85))
    parts.append(ellipse(0, -246, 70, 22, fill="none", stroke_width=0.8, opacity=0.55))

    # cutaway window: four transformer plates above an 8x8 patch grid
    parts.append(rect(-60, -452, 120, 178, rx=8, fill=PAPER, stroke_width=1.9))
    parts.append(rect(-56, -448, 112, 170, rx=5, fill=PAPER, stroke_width=1.0))
    for i in (3, 2, 1, 0):
        parts.append(box(-40, -444 + i * 9, 80, 5, 4))
    parts.append(line(-48, -406, 48, -406, stroke_width=0.9, opacity=0.7))

    # 8 x 8 patch grid, one cell picked out in the accent colour
    gx0, gy0, cell = -56, -398, 14
    grid = []
    for k in range(9):
        grid.append(f"M {gx0 + k * cell},{gy0} L {gx0 + k * cell},{gy0 + 8 * cell}")
        grid.append(f"M {gx0},{gy0 + k * cell} L {gx0 + 8 * cell},{gy0 + k * cell}")
    parts.append(path(" ".join(grid), stroke_width=0.85, opacity=0.8))
    parts.append(
        rect(
            gx0 + 4 * cell,
            gy0 + 3 * cell,
            cell,
            cell,
            fill="none",
            stroke=ACCENT,
            stroke_width=2.2,
        )
    )
    # top cap and knob
    parts.append(cylinder(0, -500, 70, 22, 30, sw=1.9))
    parts.append(cylinder(0, -530, 28, 9, 30, sw=1.6))

    # collar with ten query ports
    parts.append(cylinder(0, -130, 34, 11, 40, sw=1.8))
    for i in range(10):
        px = -27 + i * 6
        if i == 5:
            parts.append(
                f'<circle cx="{f(px)}" cy="-110" r="2.6" fill="{ACCENT}" '
                f'stroke="{ACCENT}" stroke-width="1.0"/>'
            )
        else:
            parts.append(
                f'<circle cx="{f(px)}" cy="-110" r="2.3" fill="{PAPER}" '
                f'stroke="{INK}" stroke-width="1.0"/>'
            )

    # nib
    parts.append(
        path(
            "M -18,-90 C -12,-62 -5,-22 0,0 C 5,-22 12,-62 18,-90 Z",
            fill="url(#hatchDense)",
            stroke_width=1.8,
        )
    )
    parts.append(line(0, -88, 0, -10, stroke_width=1.0, opacity=0.8))
    parts.append(
        path(
            "M -4.5,-20 C -2.5,-11 -1,-4 0,0 C 1,-4 2.5,-11 4.5,-20 Z",
            fill=ACCENT,
            stroke=ACCENT,
            stroke_width=0.8,
        )
    )
    parts.append("</g>")

    # ---- two short labels ------------------------------------------------
    parts.append(text(100, 500, "ten-query drafting head", 22))
    parts.append(leader([(100, 512), (560, 512), (693, 565)]))

    parts.append(text(850, 1080, "cubic Bézier", 22))
    parts.append(leader([(850, 1068), (753, 854)]))
    parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / "dcomp_drafting_head.svg"
    svg_path.write_text(build_svg(), encoding="utf-8")
    print(svg_path)


if __name__ == "__main__":
    main()
