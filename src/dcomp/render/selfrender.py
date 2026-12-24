"""Fast self-renderer: IR -> PNG with OpenCV polygons (no Desmos involved)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dcomp.ir.model import Document, Layer
from dcomp.ir.transform import graph_to_px

_SHIFT = 4
_SCALE = 1 << _SHIFT


def _layer_color(layer: Layer) -> tuple[int, int, int]:
    value = layer.color.hex.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def _ring_points_px(ring, doc: Document) -> np.ndarray:
    points = ring.sampled if ring.sampled is not None else ring.vertices
    cs = doc.coordinate_system
    converted = [graph_to_px(float(x), float(y), cs) for x, y in points]
    arr = np.asarray(converted, dtype=np.float64) * _SCALE
    return np.rint(arr).astype(np.int32)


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


def render_self_array(doc: Document) -> np.ndarray:
    """Rasterize the IR to an HxWx3 uint8 array matching the source size."""
    width = doc.metadata.source.width_px
    height = doc.metadata.source.height_px
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for layer in doc.layers:
        color = _layer_color(layer)
        outers = [ring for ring in layer.rings if ring.role == "outer"]
        if not outers:
            continue
        # Tier P emits one expression (and therefore one paint operation) per
        # outer ring, so mirror that order here instead of filling all rings
        # of a layer into one mask (overlapping rings would otherwise cancel
        # under OpenCV's multi-contour fill rule).
        for ring in outers:
            poly = _ring_points_px(ring, doc)
            if layer.fill_opacity > 0:
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255, shift=_SHIFT, lineType=cv2.LINE_AA)
                _composite(canvas, mask, color, layer.fill_opacity)
            if layer.opacity > 0:
                mask = np.zeros((height, width), dtype=np.uint8)
                thickness = max(1, int(round(1.5)))
                cv2.polylines(
                    mask,
                    [poly],
                    True,
                    255,
                    thickness=thickness,
                    shift=_SHIFT,
                    lineType=cv2.LINE_AA,
                )
                _composite(canvas, mask, color, layer.opacity)

    return canvas


def render_self(doc: Document) -> Image.Image:
    return Image.fromarray(render_self_array(doc), mode="RGB")


def save_self_render(doc: Document, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    render_self(doc).save(target, format="PNG")
    return target
