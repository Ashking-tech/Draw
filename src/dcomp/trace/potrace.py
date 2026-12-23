"""Potrace backend: mask -> SVG (subprocess) -> traced rings."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dcomp.trace.base import Coord, TracedRing, TracedSegment, flatten_ring

_COMMANDS = set("MmLlHhVvCcSsQqTtAaZz")
_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_TRANSFORM_RE = re.compile(r"(translate|scale|matrix|rotate)\s*\(([^)]*)\)")


def potrace_available() -> bool:
    return shutil.which("potrace") is not None


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def _parse_transform(text: str | None) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float64)
    if not text:
        return matrix
    for name, raw_args in _TRANSFORM_RE.findall(text):
        args = [float(v) for v in re.split(r"[\s,]+", raw_args.strip()) if v]
        op = np.eye(3, dtype=np.float64)
        if name == "translate":
            op[0, 2] = args[0] if args else 0.0
            op[1, 2] = args[1] if len(args) > 1 else 0.0
        elif name == "scale":
            op[0, 0] = args[0] if args else 1.0
            op[1, 1] = args[1] if len(args) > 1 else op[0, 0]
        elif name == "matrix":
            if len(args) != 6:
                raise ValueError(f"bad SVG matrix transform: {raw_args!r}")
            a, b, c, d, e, f = args
            op = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif name == "rotate":
            angle = np.deg2rad(args[0] if args else 0.0)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            if len(args) == 3:
                cx, cy = args[1], args[2]
                t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
                rot = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float64)
                t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
                op = t1 @ rot @ t2
            else:
                op = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float64)
        matrix = matrix @ op
    return matrix


def _apply(matrix: np.ndarray, p: Coord) -> Coord:
    return (
        float(matrix[0, 0] * p[0] + matrix[0, 1] * p[1] + matrix[0, 2]),
        float(matrix[1, 0] * p[0] + matrix[1, 1] * p[1] + matrix[1, 2]),
    )


def _parse_path_data(d: str) -> list[dict[str, Any]]:
    """Parse the SVG path subset Potrace emits into absolute subpaths."""
    tokens = _TOKEN_RE.findall(d)
    i = 0
    cmd: str | None = None
    cur: Coord | None = None
    last_c2: Coord | None = None
    last_cmd: str | None = None
    subpaths: list[dict[str, Any]] = []
    sub: dict[str, Any] | None = None

    def nums(count: int) -> list[float]:
        nonlocal i
        if i + count > len(tokens):
            raise ValueError("truncated SVG path data")
        vals: list[float] = []
        for _ in range(count):
            tok = tokens[i]
            if tok in _COMMANDS:
                raise ValueError(f"expected number in SVG path, got {tok!r}")
            vals.append(float(tok))
            i += 1
        return vals

    while i < len(tokens):
        tok = tokens[i]
        if tok in _COMMANDS:
            cmd = tok
            i += 1
            if cmd in "Zz":
                if sub is not None:
                    start = sub["start"]
                    if (
                        cur is not None
                        and start is not None
                        and np.hypot(cur[0] - start[0], cur[1] - start[1]) > 1e-9
                    ):
                        sub["cmds"].append(("L", start))
                    sub["closed"] = True
                    subpaths.append(sub)
                    cur = start
                sub = None
                last_c2 = None
                last_cmd = "Z"
                cmd = None
                continue
            if cmd in "Mm":
                if sub is not None:
                    subpaths.append(sub)
                x, y = nums(2)
                if cmd == "m" and cur is not None:
                    p = (cur[0] + x, cur[1] + y)
                else:
                    p = (x, y)
                sub = {"start": p, "cmds": [], "closed": False}
                cur = p
                last_c2 = None
                last_cmd = "M"
                cmd = "L" if cmd == "M" else "l"
                continue

        if sub is None or cur is None or cmd is None:
            raise ValueError("SVG path does not start with M")

        upper = cmd.upper()
        relative = cmd.islower()
        if upper == "L":
            x, y = nums(2)
            end = (cur[0] + x, cur[1] + y) if relative else (x, y)
            sub["cmds"].append(("L", end))
            cur = end
            last_c2 = None
            last_cmd = "L"
        elif upper == "H":
            (x,) = nums(1)
            end_x = cur[0] + x if relative else x
            end = (end_x, cur[1])
            sub["cmds"].append(("L", end))
            cur = end
            last_c2 = None
            last_cmd = "L"
        elif upper == "V":
            (y,) = nums(1)
            end_y = cur[1] + y if relative else y
            end = (cur[0], end_y)
            sub["cmds"].append(("L", end))
            cur = end
            last_c2 = None
            last_cmd = "L"
        elif upper == "C":
            v = nums(6)
            if relative:
                c1 = (cur[0] + v[0], cur[1] + v[1])
                c2 = (cur[0] + v[2], cur[1] + v[3])
                end = (cur[0] + v[4], cur[1] + v[5])
            else:
                c1, c2, end = (v[0], v[1]), (v[2], v[3]), (v[4], v[5])
            sub["cmds"].append(("C", c1, c2, end))
            cur = end
            last_c2 = c2
            last_cmd = "C"
        elif upper == "S":
            v = nums(4)
            if last_cmd in ("C", "S") and last_c2 is not None:
                c1 = (2 * cur[0] - last_c2[0], 2 * cur[1] - last_c2[1])
            else:
                c1 = cur
            if relative:
                c2 = (cur[0] + v[0], cur[1] + v[1])
                end = (cur[0] + v[2], cur[1] + v[3])
            else:
                c2, end = (v[0], v[1]), (v[2], v[3])
            sub["cmds"].append(("C", c1, c2, end))
            cur = end
            last_c2 = c2
            last_cmd = "S"
        elif upper in ("Q", "T", "A"):
            raise ValueError(f"unsupported SVG path command {cmd!r}")
        else:
            raise ValueError(f"unexpected SVG path command {cmd!r}")

    if sub is not None:
        subpaths.append(sub)
    return subpaths


def _subpath_to_ring(
    start: Coord,
    cmds: list[tuple[Any, ...]],
    matrix: np.ndarray,
    ring_id: str,
) -> TracedRing | None:
    verts: list[Coord] = [_apply(matrix, start)]
    segs: list[TracedSegment] = []
    cur_t = verts[0]

    for cmd in cmds:
        if cmd[0] == "L":
            end = cmd[1]
            end_t = _apply(matrix, end)
            if float(np.hypot(end_t[0] - cur_t[0], end_t[1] - cur_t[1])) < 1e-9:
                continue
            segs.append(TracedSegment("line", len(verts) - 1, len(verts)))
            verts.append(end_t)
            cur_t = end_t
        else:
            _, c1, c2, end = cmd
            c1_t = _apply(matrix, c1)
            c2_t = _apply(matrix, c2)
            end_t = _apply(matrix, end)
            segs.append(TracedSegment("cubic", len(verts) - 1, len(verts), c1_t, c2_t))
            verts.append(end_t)
            cur_t = end_t

    if not segs:
        return None
    if float(np.hypot(verts[-1][0] - verts[0][0], verts[-1][1] - verts[0][1])) < 1e-6:
        verts.pop()
        segs[-1] = TracedSegment(segs[-1].kind, segs[-1].v0, 0, segs[-1].c1, segs[-1].c2)
    else:
        segs.append(TracedSegment("line", len(verts) - 1, 0))

    n = len(verts)
    if n < 3 or len(segs) != n:
        return None
    ring = TracedRing(
        id=ring_id,
        role="outer",
        parent=None,
        closed=True,
        area_px=0.0,
        vertices=verts,
        segments=segs,
        sampled=None,
    )
    ring.sampled = flatten_ring(ring, samples_per_cubic=4)
    return ring


def parse_svg(svg_text: str) -> list[TracedRing]:
    """Parse Potrace SVG output into tagged (un-parented) rings."""
    root = ET.fromstring(svg_text)
    rings: list[TracedRing] = []
    counter = 0

    def walk(elem: ET.Element, parent_matrix: np.ndarray) -> None:
        nonlocal counter
        local = _parse_transform(elem.attrib.get("transform"))
        matrix = parent_matrix @ local
        tag = elem.tag.split("}")[-1]
        if tag == "path":
            d = elem.attrib.get("d", "")
            for sub in _parse_path_data(d):
                ring = _subpath_to_ring(sub["start"], sub["cmds"], matrix, ring_id=f"tmp{counter}")
                counter += 1
                if ring is not None:
                    rings.append(ring)
        for child in elem:
            walk(child, matrix)

    walk(root, np.eye(3, dtype=np.float64))
    return rings


def trace_mask_potrace(
    mask: np.ndarray,
    *,
    turdsize: int = 2,
    alphamax: float = 1.334,
    opttolerance: float = 0.0,
    unit: int = 10,
) -> list[TracedRing]:
    """Run Potrace on a boolean mask and return traced rings in pixel coordinates."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("trace_mask_potrace expects a 2-D mask")
    if not binary.any():
        return []
    # Potrace traces dark pixels on a light background.
    pgm = np.where(binary, 0, 255).astype(np.uint8)
    with tempfile.TemporaryDirectory(prefix="dcomp-potrace-") as tmp:
        tmpdir = Path(tmp)
        pgm_path = tmpdir / "mask.pgm"
        svg_path = tmpdir / "mask.svg"
        Image.fromarray(pgm, mode="L").save(pgm_path)
        cmd = [
            "potrace",
            "-b",
            "svg",
            "-t",
            str(int(turdsize)),
            "-a",
            f"{alphamax:g}",
            "-O",
            f"{opttolerance:g}",
            "-u",
            str(int(unit)),
            "-o",
            str(svg_path),
            str(pgm_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"potrace failed: {proc.stderr.strip() or proc.returncode}")
        svg_text = svg_path.read_text(encoding="utf-8")
    return parse_svg(svg_text)
