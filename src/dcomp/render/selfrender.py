"""Fast self-renderer: IR -> PNG with OpenCV (no Desmos involved).

Tier P paints each outer polygon (fill + stroke) in layer order. Tiers PL/C
paint coarse fill polygons only, then stroke cubic/line outlines for the same
selected layers the emitter chooses, sampling cubics through the shared
power-basis conversion. This mirrors what the Desmos expressions draw.

Each layer accumulates its outer rings into one fill mask and one stroke mask
(separate ``fillPoly``/``polylines`` calls, so overlapping rings union rather
than cancel) and composites each mask once. That keeps the renderer fast on
texture-like images with thousands of tiny regions while preserving paint
order and per-layer opacity.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dcomp.ir.curves import cubic_power_basis, fill_points_for_ring
from dcomp.ir.model import Document, Layer, Ring
from dcomp.ir.selection import selected_curve_layer_ids
from dcomp.ir.transform import graph_to_px

_SHIFT = 4
_SCALE = 1 << _SHIFT
_CURVE_SAMPLES = 12


def _layer_color(layer: Layer) -> tuple[int, int, int]:
    value = layer.color.hex.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _graph_points_px(points, doc: Document) -> np.ndarray:
    cs = doc.coordinate_system
    converted = [graph_to_px(float(x), float(y), cs) for x, y in points]
    arr = np.asarray(converted, dtype=np.float64) * _SCALE
    return np.rint(arr).astype(np.int32)


def _ring_points_px(ring, doc: Document) -> np.ndarray:
    points = ring.sampled if ring.sampled is not None else ring.vertices
    return _graph_points_px(points, doc)


def _curve_points_graph(ring: Ring, *, samples_per_cubic: int = _CURVE_SAMPLES):
    if not ring.vertices:
        return []
    pts: list[tuple[float, float]] = [(float(ring.vertices[0][0]), float(ring.vertices[0][1]))]
    for seg in ring.segments:
        p0 = (float(ring.vertices[seg.v0][0]), float(ring.vertices[seg.v0][1]))
        p1 = (float(ring.vertices[seg.v1][0]), float(ring.vertices[seg.v1][1]))
        if seg.kind == "line" or seg.c1 is None or seg.c2 is None:
            pts.append(p1)
            continue
        c1 = (float(seg.c1[0]), float(seg.c1[1]))
        c2 = (float(seg.c2[0]), float(seg.c2[1]))
        ax, bx, cx, dx, ay, by, cy, dy = cubic_power_basis(p0, c1, c2, p1)
        for k in range(1, samples_per_cubic + 1):
            t = k / samples_per_cubic
            x = ((ax * t + bx) * t + cx) * t + dx
            y = ((ay * t + by) * t + cy) * t + dy
            pts.append((x, y))
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) < 1e-6:
        pts.pop()
    return pts


def _composite(
    canvas: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float
) -> None:
    if alpha <= 0:
        return
    a = (mask.astype(np.float32) / 255.0) * np.float32(alpha)
    a = a[:, :, None]
    rgb = np.asarray(color, dtype=np.float32)[None, None, :]
    blended = canvas.astype(np.float32) * (1.0 - a) + rgb * a
    canvas[:] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _draw_fill(mask: np.ndarray, poly: np.ndarray) -> None:
    cv2.fillPoly(mask, [poly], 255, shift=_SHIFT, lineType=cv2.LINE_AA)


def _draw_polyline(mask: np.ndarray, poly: np.ndarray, *, closed: bool = True) -> None:
    thickness = max(1, int(round(1.5)))
    cv2.polylines(
        mask,
        [poly],
        closed,
        255,
        thickness=thickness,
        shift=_SHIFT,
        lineType=cv2.LINE_AA,
    )


def _render_tier_p(canvas: np.ndarray, doc: Document) -> None:
    height, width = canvas.shape[:2]
    for layer in doc.layers:
        color = _layer_color(layer)
        outers = [ring for ring in layer.rings if ring.role == "outer"]
        if not outers:
            continue
        fill_mask = np.zeros((height, width), dtype=np.uint8)
        line_mask = np.zeros((height, width), dtype=np.uint8)
        for ring in outers:
            poly = _ring_points_px(ring, doc)
            _draw_fill(fill_mask, poly)
            _draw_polyline(line_mask, poly)
        _composite(canvas, fill_mask, color, layer.fill_opacity)
        _composite(canvas, line_mask, color, layer.opacity)


def _render_curve_tier(canvas: np.ndarray, doc: Document, tier: str) -> None:
    height, width = canvas.shape[:2]
    selected = selected_curve_layer_ids(doc, tier=tier)
    for layer in doc.layers:
        color = _layer_color(layer)
        outers = [ring for ring in layer.rings if ring.role == "outer"]
        if not outers:
            continue
        draw_outline = layer.id in selected and layer.opacity > 0
        fill_mask = np.zeros((height, width), dtype=np.uint8)
        line_mask = np.zeros((height, width), dtype=np.uint8) if draw_outline else None
        for ring in outers:
            fill_points = fill_points_for_ring(ring)
            _draw_fill(fill_mask, _graph_points_px(fill_points, doc))
            if line_mask is not None:
                outline = _curve_points_graph(ring)
                if len(outline) >= 2:
                    _draw_polyline(line_mask, _graph_points_px(outline, doc))
        _composite(canvas, fill_mask, color, layer.fill_opacity)
        if line_mask is not None:
            _composite(canvas, line_mask, color, layer.opacity)


def _render_line_tier(canvas: np.ndarray, doc: Document) -> None:
    """Stroke-only renderer for line-art documents (open or closed rings)."""
    height, width = canvas.shape[:2]
    raw_width = doc.metadata.config.get("stroke_width", 1.5)
    try:
        stroke_width = float(raw_width)
    except (TypeError, ValueError):
        stroke_width = 1.5
    if not stroke_width > 0:
        stroke_width = 1.5
    thickness = max(1, int(round(stroke_width)))

    for layer in doc.layers:
        if layer.opacity <= 0:
            continue
        color = _layer_color(layer)
        line_mask = np.zeros((height, width), dtype=np.uint8)
        drew = False
        for ring in layer.rings:
            outline = _curve_points_graph(ring)
            if len(outline) < 2:
                continue
            poly = _graph_points_px(outline, doc)
            cv2.polylines(
                line_mask,
                [poly],
                bool(ring.closed),
                255,
                thickness=thickness,
                shift=_SHIFT,
                lineType=cv2.LINE_AA,
            )
            drew = True
        if drew:
            _composite(canvas, line_mask, color, layer.opacity)


def render_self_array(doc: Document) -> np.ndarray:
    """Rasterize the IR to an HxWx3 uint8 array matching the source size."""
    width = doc.metadata.source.width_px
    height = doc.metadata.source.height_px
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    tier = str(doc.metadata.config.get("tier", "polygon"))
    if tier == "polyline":
        tier = "pl"
    if tier == "line" or doc.metadata.config.get("output_mode") == "line":
        _render_line_tier(canvas, doc)
    elif tier == "polygon":
        _render_tier_p(canvas, doc)
    elif tier in ("pl", "curve"):
        _render_curve_tier(canvas, doc, tier)
    else:
        # Unknown/legacy tier metadata: fall back to safe tier-P semantics.
        _render_tier_p(canvas, doc)
    return canvas


def render_self(doc: Document) -> Image.Image:
    return Image.fromarray(render_self_array(doc), mode="RGB")


def save_self_render(doc: Document, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    render_self(doc).save(target, format="PNG")
    return target
