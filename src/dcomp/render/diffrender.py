"""Pure-PyTorch differentiable rasterizer for cubic Bézier strokes (M4.1).

Coordinates are normalized image coordinates in ``[0, 1]`` (x right, y down),
mapped to pixel centers via ``x_px = x * (width - 1)`` and
``y_px = y * (height - 1)``.  Each cubic is sampled into a polyline and
rasterized through an anti-aliased signed-distance falloff.  The result is an
ink-coverage map in ``[0, 1]`` where 1 is full ink and 0 is background.

The implementation uses local bounding boxes per cubic segment so rendering
does not allocate a full ``N x H x W`` tensor for every stroke.  It is
intentionally small and deterministic; M4.2 uses it for rendering losses and
M4.4 can reuse it for test-time refinement.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_EPS = 1e-12


def sample_cubic(segments: torch.Tensor, samples_per_segment: int = 16) -> torch.Tensor:
    """Sample cubic Bézier segments.

    Args:
        segments: ``(N, 4, 2)`` control points ``(p0, c1, c2, p3)`` in
            normalized coordinates.
        samples_per_segment: number of samples per cubic (including endpoints).

    Returns:
        ``(N, samples_per_segment, 2)`` sampled points.
    """
    if segments.ndim != 3 or segments.shape[1:] != (4, 2):
        raise ValueError(f"segments must have shape (N, 4, 2), got {tuple(segments.shape)}")
    if samples_per_segment < 2:
        raise ValueError("samples_per_segment must be >= 2")
    dtype = segments.dtype
    device = segments.device
    t = torch.linspace(0.0, 1.0, samples_per_segment, dtype=dtype, device=device)
    t = t.view(1, -1, 1)
    mt = 1.0 - t
    p0 = segments[:, 0, :].unsqueeze(1)
    c1 = segments[:, 1, :].unsqueeze(1)
    c2 = segments[:, 2, :].unsqueeze(1)
    p3 = segments[:, 3, :].unsqueeze(1)
    return (mt**3) * p0 + (3.0 * mt**2 * t) * c1 + (3.0 * mt * t**2) * c2 + (t**3) * p3


def _coverage_for_segment(
    segment: torch.Tensor,
    *,
    height: int,
    width: int,
    stroke_width: torch.Tensor | float,
    samples_per_segment: int,
) -> torch.Tensor:
    """Render one cubic ``(4, 2)`` to a full ``(height, width)`` coverage map."""
    dtype = segment.dtype
    device = segment.device
    zero = torch.zeros((height, width), dtype=dtype, device=device)
    if height < 1 or width < 1:
        raise ValueError("height and width must be >= 1")

    pts_norm = sample_cubic(segment.unsqueeze(0), samples_per_segment)[0]
    scale = torch.tensor([max(width - 1, 1), max(height - 1, 1)], dtype=dtype, device=device)
    pts = pts_norm * scale  # pixel coordinates
    pts_detached = pts.detach()
    sw_t = (
        stroke_width
        if isinstance(stroke_width, torch.Tensor)
        else torch.tensor(float(stroke_width), dtype=dtype, device=device)
    )
    radius_t = sw_t * 0.5
    radius_detached = float(radius_t.detach().clamp_min(0.0).item())
    margin = radius_detached + 2.0

    min_x = float(pts_detached[:, 0].min().item()) - margin
    max_x = float(pts_detached[:, 0].max().item()) + margin
    min_y = float(pts_detached[:, 1].min().item()) - margin
    max_y = float(pts_detached[:, 1].max().item()) + margin
    x0 = max(0, int(torch.floor(torch.tensor(min_x)).item()))
    x1 = min(width, int(torch.ceil(torch.tensor(max_x)).item()) + 1)
    y0 = max(0, int(torch.floor(torch.tensor(min_y)).item()))
    y1 = min(height, int(torch.ceil(torch.tensor(max_y)).item()) + 1)
    if x0 >= x1 or y0 >= y1:
        return zero

    xs = torch.arange(x0, x1, dtype=dtype, device=device)
    ys = torch.arange(y0, y1, dtype=dtype, device=device)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    grid = torch.stack((grid_x, grid_y), dim=-1)  # (h, w, 2)

    dists: list[torch.Tensor] = []
    for idx in range(samples_per_segment - 1):
        a = pts[idx]
        b = pts[idx + 1]
        ab = b - a
        denom = (ab * ab).sum().clamp_min(_EPS)
        ap = grid - a
        t = ((ap * ab).sum(dim=-1) / denom).clamp(0.0, 1.0)
        proj = a + t.unsqueeze(-1) * ab
        d2 = ((grid - proj) ** 2).sum(dim=-1)
        dists.append(d2)
    d2_min = torch.stack(dists, dim=0).min(dim=0).values
    dist = torch.sqrt(d2_min.clamp_min(1e-12))

    # Linear anti-aliased ramp, then smoothstep for a soft edge.
    coverage = ((radius_t + 0.5) - dist).clamp(0.0, 1.0)
    coverage = coverage * coverage * (3.0 - 2.0 * coverage)
    return F.pad(
        coverage,
        (x0, width - x1, y0, height - y1),
    )


def _render_single(
    segments: torch.Tensor,
    *,
    height: int,
    width: int,
    stroke_width: float | torch.Tensor = 2.0,
    valid: torch.Tensor | None,
    widths: torch.Tensor | None,
    samples_per_segment: int,
) -> torch.Tensor:
    n = segments.shape[0]
    dtype = segments.dtype
    device = segments.device
    canvas = torch.zeros((height, width), dtype=dtype, device=device)
    if n == 0:
        return canvas
    if valid is None:
        valid = torch.ones((n,), dtype=torch.bool, device=device)
    if valid.shape != (n,):
        raise ValueError(f"valid must have shape ({n},), got {tuple(valid.shape)}")
    if widths is not None and widths.shape != (n,):
        raise ValueError(f"widths must have shape ({n},), got {tuple(widths.shape)}")

    for idx in range(n):
        if not bool(valid[idx].detach().item()):
            continue
        sw = widths[idx] if widths is not None else stroke_width
        if isinstance(sw, torch.Tensor) and float(sw.detach().item()) <= 0:
            continue
        if not isinstance(sw, torch.Tensor) and float(sw) <= 0:
            continue
        seg_cov = _coverage_for_segment(
            segments[idx],
            height=height,
            width=width,
            stroke_width=sw,
            samples_per_segment=samples_per_segment,
        )
        # Max compositing keeps overlapping strokes from darkening twice.
        canvas = torch.maximum(canvas, seg_cov)
    return canvas


def render_strokes(
    segments: torch.Tensor,
    *,
    height: int,
    width: int,
    stroke_width: float | torch.Tensor = 2.0,
    valid: torch.Tensor | None = None,
    widths: torch.Tensor | None = None,
    samples_per_segment: int = 16,
) -> torch.Tensor:
    """Differentiably rasterize cubic Bézier strokes to ink coverage.

    Args:
        segments: ``(N, 4, 2)`` control points in normalized ``[0, 1]``
            coordinates, or batched ``(B, N, 4, 2)``.
        height, width: target raster dimensions.
        stroke_width: fallback line width in pixels.
        valid: optional bool mask matching ``(N,)`` or ``(B, N)``. Invalid
            curves are ignored.
        widths: optional per-curve line widths matching ``(N,)`` or
            ``(B, N)``.
        samples_per_segment: polyline samples per cubic for SDF rasterization.

    Returns:
        Coverage tensor in ``[0, 1]`` with shape ``(H, W)`` for 3-D input or
        ``(B, H, W)`` for 4-D input.
    """
    if segments.ndim == 3:
        if segments.shape[1:] != (4, 2):
            raise ValueError(f"segments must have shape (N, 4, 2), got {tuple(segments.shape)}")
        return _render_single(
            segments,
            height=height,
            width=width,
            stroke_width=stroke_width,
            valid=valid,
            widths=widths,
            samples_per_segment=samples_per_segment,
        )
    if segments.ndim == 4:
        if segments.shape[2:] != (4, 2):
            raise ValueError(
                f"batched segments must have shape (B, N, 4, 2), got {tuple(segments.shape)}"
            )
        batch, n = segments.shape[0], segments.shape[1]
        if valid is not None and valid.shape != (batch, n):
            raise ValueError(f"valid must have shape ({batch}, {n}), got {tuple(valid.shape)}")
        if widths is not None and widths.shape != (batch, n):
            raise ValueError(f"widths must have shape ({batch}, {n}), got {tuple(widths.shape)}")
        outputs = []
        for b in range(batch):
            outputs.append(
                _render_single(
                    segments[b],
                    height=height,
                    width=width,
                    stroke_width=stroke_width,
                    valid=valid[b] if valid is not None else None,
                    widths=widths[b] if widths is not None else None,
                    samples_per_segment=samples_per_segment,
                )
            )
        return torch.stack(outputs, dim=0)
    raise ValueError(
        f"segments must have shape (N, 4, 2) or (B, N, 4, 2), got {tuple(segments.shape)}"
    )


def render_stroke_windows(
    segments: torch.Tensor,
    *,
    height: int,
    width: int,
    origins: torch.Tensor,
    window_size: int,
    stroke_width: float = 2.0,
    samples_per_segment: int = 16,
) -> torch.Tensor:
    """Rasterize each cubic into its own local pixel window.

    Args:
        segments: ``(N, 4, 2)`` normalized global coordinates, same convention
            as :func:`render_strokes`.
        height, width: full image dimensions in pixels.
        origins: integer ``(N, 2)`` top-left pixel of each stroke's window.
        window_size: square window side length in pixels.

    Returns:
        ``(N, window_size, window_size)`` coverage, with pixels outside the
        image masked to zero.  Each stroke is rendered independently so this is
        vectorized and cheap for local post-prediction refinement.
    """
    if segments.ndim != 3 or segments.shape[1:] != (4, 2):
        raise ValueError(f"segments must have shape (N, 4, 2), got {tuple(segments.shape)}")
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    n = segments.shape[0]
    dtype = segments.dtype
    device = segments.device
    s = int(window_size)
    if n == 0:
        return torch.zeros((0, s, s), dtype=dtype, device=device)
    origins_t = torch.as_tensor(origins, dtype=dtype, device=device)
    if origins_t.shape != (n, 2):
        raise ValueError(f"origins must have shape ({n}, 2), got {tuple(origins_t.shape)}")
    scale = torch.tensor(
        [float(max(width - 1, 1)), float(max(height - 1, 1))],
        dtype=dtype,
        device=device,
    )
    pts = sample_cubic(segments, samples_per_segment) * scale  # (N, T, 2) pixels
    axis = torch.arange(s, dtype=dtype, device=device)
    gx = origins_t[:, 0].view(n, 1, 1) + axis.view(1, 1, s)  # (N, 1, S)
    gy = origins_t[:, 1].view(n, 1, 1) + axis.view(1, s, 1)  # (N, S, 1)
    min_d2 = None
    for idx in range(samples_per_segment - 1):
        a = pts[:, idx]
        ab = pts[:, idx + 1] - a
        ax = a[:, 0].view(n, 1, 1)
        ay = a[:, 1].view(n, 1, 1)
        abx = ab[:, 0].view(n, 1, 1)
        aby = ab[:, 1].view(n, 1, 1)
        denom = (abx * abx + aby * aby).clamp_min(_EPS)
        dx = gx - ax
        dy = gy - ay
        t = ((dx * abx + dy * aby) / denom).clamp(0.0, 1.0)
        d2 = (dx - t * abx) ** 2 + (dy - t * aby) ** 2
        min_d2 = d2 if min_d2 is None else torch.minimum(min_d2, d2)
    dist = torch.sqrt(min_d2.clamp_min(1e-12))
    radius = float(stroke_width) * 0.5
    coverage = ((radius + 0.5) - dist).clamp(0.0, 1.0)
    coverage = coverage * coverage * (3.0 - 2.0 * coverage)
    in_bounds = (
        (gx >= 0.0)
        & (gx <= float(width - 1))
        & (gy >= 0.0)
        & (gy <= float(height - 1))
    )
    return coverage * in_bounds.to(dtype)


def coverage_to_rgb(
    coverage: torch.Tensor,
    *,
    background: float | torch.Tensor = 1.0,
    ink: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    """Composite ink coverage onto a background into an RGB tensor."""
    if coverage.ndim not in (2, 3):
        raise ValueError("coverage must have shape (H, W) or (B, H, W)")
    a = coverage.unsqueeze(-1)
    bg = torch.as_tensor(background, dtype=coverage.dtype, device=coverage.device)
    fg = torch.as_tensor(ink, dtype=coverage.dtype, device=coverage.device)
    if bg.ndim == 0:
        bg = bg.expand(3)
    if fg.ndim == 0:
        fg = fg.expand(3)
    return bg * (1.0 - a) + fg * a
