"""Post-prediction cubic refinement against the XDoG line map.

Training-free test-time optimization of predicted cubic control points using
the local-window differentiable rasterizer in ``dcomp.render.diffrender``.
Each stroke is snapped to the blurred line map inside a band around its initial
geometry, with anchor/curvature regularization to prevent wild deformation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import torch

from dcomp.render.diffrender import render_stroke_windows


@dataclass(frozen=True)
class RefinementConfig:
    steps: int = 24
    lr_px: float = 0.5
    window_size: int = 96
    band_px: float = 8.0
    blur_sigma_px: float = 2.0
    final_blur_sigma_px: float = 1.0
    anchor_weight: float = 0.003
    smooth_weight: float = 0.01
    samples_per_segment: int = 16
    stroke_width: float = 1.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_device(requested: str | torch.device) -> torch.device:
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


def _crop_batch(arr: torch.Tensor, origins: torch.Tensor, size: int) -> torch.Tensor:
    """Gather ``(N, S, S)`` crops from a padded ``(H, W)`` tensor."""
    device = arr.device
    axis = torch.arange(size, device=device)
    ys = origins[:, 1].view(-1, 1) + axis.view(1, -1)
    xs = origins[:, 0].view(-1, 1) + axis.view(1, -1)
    return arr[ys.unsqueeze(-1), xs.unsqueeze(1)]


def refine_strokes(
    points_px: np.ndarray,
    line_map: np.ndarray,
    *,
    config: RefinementConfig | None = None,
    device: str | torch.device = "auto",
) -> np.ndarray:
    """Snap predicted cubic strokes to an XDoG line map.

    Args:
        points_px: ``(N, 4, 2)`` predicted control points in pixel coords.
        line_map: ``(H, W)`` soft ink map in ``[0, 1]``.

    Returns:
        Refined ``(N, 4, 2)`` float64 pixel control points in image bounds.
    """
    cfg = config or RefinementConfig()
    pts_np = np.asarray(points_px, dtype=np.float64)
    if pts_np.ndim != 3 or pts_np.shape[1:] != (4, 2):
        raise ValueError(f"points_px must have shape (N, 4, 2), got {pts_np.shape}")
    lm = np.asarray(line_map, dtype=np.float32)
    if lm.ndim != 2 or lm.shape[0] < 1 or lm.shape[1] < 1:
        raise ValueError("line_map must be a non-empty 2-D array")
    if cfg.steps < 0 or cfg.lr_px <= 0:
        raise ValueError("steps must be >= 0 and lr_px > 0")
    if cfg.window_size < 1 or cfg.band_px <= 0:
        raise ValueError("window_size must be >= 1 and band_px > 0")
    n = pts_np.shape[0]
    if n == 0:
        return pts_np.copy()
    height, width = int(lm.shape[0]), int(lm.shape[1])
    if cfg.steps == 0:
        return pts_np.copy()

    dev = _resolve_device(device)
    size = int(cfg.window_size)
    # Pad the line map at bottom/right so fixed-size crops always fit.
    pad_h = max(height, size)
    pad_w = max(width, size)
    lm_pad = np.zeros((pad_h, pad_w), dtype=np.float32)
    lm_pad[:height, :width] = lm

    # Window origins are fixed around each initial stroke's bounding box center.
    t = np.linspace(0.0, 1.0, 16, dtype=np.float64)[None, :, None]
    u = 1.0 - t
    sampled_np = (
        (u**3) * pts_np[:, 0:1]
        + 3.0 * (u**2) * t * pts_np[:, 1:2]
        + 3.0 * u * (t**2) * pts_np[:, 2:3]
        + (t**3) * pts_np[:, 3:4]
    )
    centers = 0.5 * (sampled_np.min(axis=1) + sampled_np.max(axis=1))
    max_ox = max(pad_w - size, 0)
    max_oy = max(pad_h - size, 0)
    origins_np = np.empty((n, 2), dtype=np.int64)
    origins_np[:, 0] = np.clip(
        np.floor(centers[:, 0] - size * 0.5).astype(np.int64), 0, max_ox
    )
    origins_np[:, 1] = np.clip(
        np.floor(centers[:, 1] - size * 0.5).astype(np.int64), 0, max_oy
    )
    origins_t = torch.from_numpy(origins_np).to(dev)

    pts_init = torch.from_numpy(pts_np.astype(np.float32)).to(dev)
    points = pts_init.clone().requires_grad_(True)
    scale = torch.tensor(
        [float(max(width - 1, 1)), float(max(height - 1, 1))],
        dtype=torch.float32,
        device=dev,
    )

    def render(points_t: torch.Tensor, *, stroke_width: float) -> torch.Tensor:
        normed = points_t / scale.view(1, 1, 2)
        return render_stroke_windows(
            normed,
            height=height,
            width=width,
            origins=origins_t,
            window_size=size,
            stroke_width=stroke_width,
            samples_per_segment=cfg.samples_per_segment,
        )

    with torch.no_grad():
        band = render(pts_init, stroke_width=2.0 * cfg.band_px)
        band_mask = (band > 0.01).to(torch.float32)
    band_norm = (band_mask.sum(dim=(1, 2)).clamp_min(1.0)).view(n, 1, 1)

    def target_crops(sigma: float) -> torch.Tensor:
        if sigma > 0:
            blurred = cv2.GaussianBlur(lm_pad, (0, 0), float(sigma))
        else:
            blurred = lm_pad
        arr_t = torch.from_numpy(np.ascontiguousarray(blurred)).to(dev)
        return _crop_batch(arr_t, origins_t, size)

    sigma_coarse = max(float(cfg.blur_sigma_px), float(cfg.final_blur_sigma_px))
    sigma_fine = float(cfg.final_blur_sigma_px)
    targets = [target_crops(sigma_coarse)]
    if cfg.steps > 1 and sigma_fine < sigma_coarse:
        targets.append(target_crops(sigma_fine))
    coarse_steps = cfg.steps if len(targets) == 1 else max(1, (cfg.steps * 3) // 5)

    span = torch.clamp(
        (pts_init.max(dim=1).values - pts_init.min(dim=1).values).amax(dim=1),
        min=1.0,
    ).view(n, 1, 1)

    optimizer = torch.optim.Adam([points], lr=float(cfg.lr_px))
    for step in range(cfg.steps):
        target = targets[0] if step < coarse_steps or len(targets) == 1 else targets[1]
        optimizer.zero_grad(set_to_none=True)
        cov = render(points, stroke_width=cfg.stroke_width)
        vis = (((cov - target) ** 2) * band_mask).sum(dim=(1, 2)) / band_norm.view(n)
        anchor = ((points - pts_init) ** 2).mean(dim=(1, 2))
        d1 = points[:, 1] - points[:, 0]
        d2 = points[:, 2] - points[:, 1]
        d3 = points[:, 3] - points[:, 2]
        curv = (((d2 - d1) / span) ** 2 + ((d3 - d2) / span) ** 2).mean(dim=(1, 2))
        loss = (vis + cfg.anchor_weight * anchor + cfg.smooth_weight * curv).mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            points[:, :, 0].clamp_(0.0, float(width - 1))
            points[:, :, 1].clamp_(0.0, float(height - 1))

    return points.detach().cpu().numpy().astype(np.float64)


__all__ = ["RefinementConfig", "refine_strokes"]
