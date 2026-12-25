"""Stroke-JSON rasterization via the pure-PyTorch differentiable rasterizer."""

from __future__ import annotations

import numpy as np
import torch

from dcomp.ir.strokes import StrokeDocument
from dcomp.render.diffrender import render_strokes


def stroke_document_to_tensors(
    doc: StrokeDocument,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(segments, valid)`` tensors for a stroke document.

    ``segments`` has shape ``(N, 4, 2)`` in normalised image coordinates
    ``[0, 1]``; ``valid`` is all-True of shape ``(N,)``.
    """
    n = len(doc.strokes)
    if n == 0:
        return (
            torch.zeros((0, 4, 2), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.bool),
        )
    segments = torch.from_numpy(doc.to_normalized()).float()
    valid = torch.ones((n,), dtype=torch.bool)
    return segments, valid


def rasterize_stroke_document_tensor(
    doc: StrokeDocument,
    *,
    height: int | None = None,
    width: int | None = None,
    stroke_width: float = 1.5,
    samples_per_segment: int = 16,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Rasterize a stroke document to a coverage tensor ``(H, W)`` in ``[0, 1]``."""
    target_height = int(doc.image_height if height is None else height)
    target_width = int(doc.image_width if width is None else width)
    if target_height < 1 or target_width < 1:
        raise ValueError("height and width must be >= 1")
    segments, valid = stroke_document_to_tensors(doc)
    if device is not None:
        segments = segments.to(device)
        valid = valid.to(device)
    return render_strokes(
        segments,
        height=target_height,
        width=target_width,
        stroke_width=float(stroke_width),
        valid=valid,
        samples_per_segment=int(samples_per_segment),
    )


def rasterize_stroke_document(
    doc: StrokeDocument,
    *,
    height: int | None = None,
    width: int | None = None,
    stroke_width: float = 1.5,
    samples_per_segment: int = 16,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Rasterize a stroke document and return float32 coverage as numpy."""
    with torch.no_grad():
        tensor = rasterize_stroke_document_tensor(
            doc,
            height=height,
            width=width,
            stroke_width=stroke_width,
            samples_per_segment=samples_per_segment,
            device=device,
        )
    return tensor.detach().cpu().numpy().astype(np.float32)


__all__ = [
    "rasterize_stroke_document",
    "rasterize_stroke_document_tensor",
    "stroke_document_to_tensors",
]
