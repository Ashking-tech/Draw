"""Checkpoint loading and full-image patch inference -> StrokeDocument."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dcomp.ir.strokes import StrokeDocument
from dcomp.ml.data.patches import PATCH_SIZE, tile_origins
from dcomp.ml.merge import PatchStroke, merge_patch_strokes
from dcomp.ml.models import StrokeModelConfig, StrokePredictor
from dcomp.ml.refine import RefinementConfig, refine_strokes


@dataclass(frozen=True)
class VectorizationResult:
    document: StrokeDocument
    patch_count: int
    candidate_strokes: int
    kept_strokes: int
    inference_ms: float
    threshold: float


def resolve_device(requested: str | torch.device = "auto") -> torch.device:
    if isinstance(requested, torch.device):
        return requested
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"unknown device {requested!r}")


def load_stroke_model(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> tuple[StrokePredictor, dict[str, Any]]:
    """Load a training checkpoint into an eval-mode StrokePredictor."""
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path} is not a dcomp stroke model checkpoint")
    cfg_data = payload.get("model_config") or {}
    cfg = StrokeModelConfig(**cfg_data)
    model = StrokePredictor(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(resolve_device(device))
    model.eval()
    return model, payload


def _extract_patch_batch(
    padded: np.ndarray,
    origins: list[tuple[int, int]],
    *,
    patch_size: int,
) -> np.ndarray:
    patches = np.empty((len(origins), 1, patch_size, patch_size), dtype=np.float32)
    for i, (x, y) in enumerate(origins):
        patches[i, 0] = padded[y : y + patch_size, x : x + patch_size]
    return patches


def vectorize_line_map(
    model: StrokePredictor,
    line_map: np.ndarray,
    *,
    threshold: float = 0.5,
    max_strokes: int | None = None,
    dedupe_tolerance_px: float = 2.5,
    join_gap_px: float = 14.0,
    join_max_angle_deg: float = 25.0,
    join_max_fit_error_px: float = 3.0,
    batch_size: int = 64,
    patch_size: int = PATCH_SIZE,
    device: str | torch.device = "auto",
    samples_per_segment: int = 12,
    refine_config: RefinementConfig | None = None,
) -> VectorizationResult:
    """Tile a full-image line map, run model, merge duplicates, export strokes."""
    arr = np.asarray(line_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("line_map must be a 2D array")
    height, width = arr.shape
    if height < 1 or width < 1:
        raise ValueError("line_map must be non-empty")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    pad_h = max(height, patch_size)
    pad_w = max(width, patch_size)
    padded = np.zeros((pad_h, pad_w), dtype=np.float32)
    padded[:height, :width] = arr
    origins = [
        (x, y)
        for y in tile_origins(height, patch_size=patch_size, stride=patch_size - 8)
        for x in tile_origins(width, patch_size=patch_size, stride=patch_size - 8)
    ]
    dev = resolve_device(device)
    model_device = next(model.parameters()).device
    if dev != model_device:
        dev = model_device

    start = time.perf_counter()
    candidates: list[PatchStroke] = []
    with torch.no_grad():
        for start_idx in range(0, len(origins), batch_size):
            batch_origins = origins[start_idx : start_idx + batch_size]
            batch_np = _extract_patch_batch(padded, batch_origins, patch_size=patch_size)
            batch = torch.from_numpy(batch_np).to(dev)
            out = model(batch)
            points = out["points"].detach().cpu().numpy()
            probs = torch.sigmoid(out["exist_logits"]).detach().cpu().numpy()
            for i, origin in enumerate(batch_origins):
                ox, oy = float(origin[0]), float(origin[1])
                for k in range(points.shape[1]):
                    prob = float(probs[i, k])
                    if prob < threshold:
                        continue
                    pts = points[i, k].astype(np.float64).copy()
                    pts[:, 0] = np.clip(pts[:, 0] * (patch_size - 1) + ox, 0.0, width - 1.0)
                    pts[:, 1] = np.clip(pts[:, 1] * (patch_size - 1) + oy, 0.0, height - 1.0)
                    candidates.append(
                        PatchStroke(points=pts, existence=prob, origin=(int(ox), int(oy)))
                    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    merged = merge_patch_strokes(
        candidates,
        dedupe_tolerance_px=dedupe_tolerance_px,
        max_strokes=None if refine_config is not None else max_strokes,
        samples=samples_per_segment,
        join_gap_px=join_gap_px,
        join_max_angle_deg=join_max_angle_deg,
        join_max_fit_error_px=join_max_fit_error_px,
    )
    if refine_config is not None and merged:
        refine_start = time.perf_counter()
        refined_points = refine_strokes(
            np.stack([np.asarray(s.points, dtype=np.float64) for s in merged]),
            arr,
            config=refine_config,
            device=dev,
        )
        refined_candidates = [
            PatchStroke(points=refined_points[i], existence=s.existence, origin=s.origin)
            for i, s in enumerate(merged)
        ]
        merged = merge_patch_strokes(
            refined_candidates,
            dedupe_tolerance_px=dedupe_tolerance_px,
            max_strokes=max_strokes,
            samples=samples_per_segment,
            join_gap_px=join_gap_px,
            join_max_angle_deg=join_max_angle_deg,
            join_max_fit_error_px=join_max_fit_error_px,
        )
        elapsed_ms += (time.perf_counter() - refine_start) * 1000.0
    stroke_lists: list[list[list[float]]] = []
    for stroke in merged:
        pts = np.asarray(stroke.points, dtype=np.float64).copy()
        # Refitting across a seam can overshoot near borders; keep controls valid.
        pts[:, 0] = np.clip(pts[:, 0], 0.0, width - 1.0)
        pts[:, 1] = np.clip(pts[:, 1], 0.0, height - 1.0)
        stroke_lists.append([[float(p[0]), float(p[1])] for p in pts])
    document = StrokeDocument.from_strokes(stroke_lists, image_width=width, image_height=height)
    return VectorizationResult(
        document=document,
        patch_count=len(origins),
        candidate_strokes=len(candidates),
        kept_strokes=len(merged),
        inference_ms=elapsed_ms,
        threshold=float(threshold),
    )


__all__ = [
    "VectorizationResult",
    "load_stroke_model",
    "resolve_device",
    "vectorize_line_map",
]
