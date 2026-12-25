"""Pipeline configuration.

Current defaults are the completed legacy fill baseline; see ``docs/GOAL.md``
for the line-art / neural stroke predictor plan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

import yaml

Tier = Literal["polygon", "pl", "curve"]
OutputMode = Literal["fill", "line"]
TraceBackend = Literal["potrace", "contour"]

_TIERS: tuple[str, ...] = ("polygon", "pl", "curve")
_OUTPUT_MODES: tuple[str, ...] = ("fill", "line")
_TIER_ALIASES: dict[str, str] = {"polyline": "pl"}
_TRACE_BACKENDS: tuple[str, ...] = ("potrace", "contour")


@dataclass(frozen=True)
class RunConfig:
    """Single configuration object for one pipeline run."""

    # M4.0 pivot: line art is the primary product; fill mode stays as the
    # legacy baseline / teacher and remains selectable with output_mode="fill".
    output_mode: OutputMode = "line"
    # Line-art extraction / rendering controls (M4.0).
    line_threshold: int = 0  # 0 = automatic Canny edge extraction; 1..255 = dark cutoff
    stroke_width: float = 1.5
    # E3: SSIM/MS-SSIM plateau around k=12 (median SSIM 0.587, MS-SSIM 0.687).
    colors: int = 12
    # E4: median SSIM peaks at epsilon=1.0 while segment count falls monotonically.
    epsilon: float = 1.0
    # E7: polygon remains the safe interactive baseline/fallback; select_tier()
    # recommends PL when the caller wants the best fidelity/cost middle tier.
    tier: Tier = "polygon"
    vertices_per_region: int = 48  # E1 / spec vertex cap.
    precision: int = 3  # Spec: ~0.01 px at graph scale; more digits buy nothing.
    seed: int = 0  # Fixed-seed determinism contract (S5).
    trace_backend: TraceBackend = "potrace"  # Backend A (M1).
    # E5: (fill_opacity=1.0, bleed=0.0) gave the best median SSIM (0.6302)
    # and lowest color DeltaE (3.34); bleed only lowered SSIM and raised seam DeltaE.
    fill_opacity: float = 1.0
    bleed_px: float = 0.0
    # E7-lite: top-4 PL matched or beat tier C on every tested image at fewer expressions.
    pl_top_layers: int = 4
    # E6: 5000 expressions (48 verts each) ~358 ms self-frame; 5000 is the
    # tested ceiling and covers the full-corpus tier-P maximum (texture: 4780).
    max_expressions: int = 5000
    # E6 + E3: covers corpus tier-P max (63675 vertices); E6 96k vertices ~146 ms.
    max_vertices: int = 70000
    max_side: int = 640  # Pre-registered corpus preprocessing bound.

    def __post_init__(self) -> None:
        if self.output_mode not in _OUTPUT_MODES:
            raise ValueError(
                f"output_mode must be one of {_OUTPUT_MODES}, got {self.output_mode!r}"
            )
        if not 0 <= self.line_threshold <= 255:
            raise ValueError("line_threshold must be in [0, 255]")
        if not 0 < self.stroke_width <= 20:
            raise ValueError("stroke_width must be in (0, 20]")
        if self.colors < 2:
            raise ValueError("colors must be >= 2")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        if self.tier in _TIER_ALIASES:
            object.__setattr__(self, "tier", _TIER_ALIASES[self.tier])
        if self.tier not in _TIERS:
            raise ValueError(f"tier must be one of {_TIERS}, got {self.tier!r}")
        if self.vertices_per_region < 3:
            raise ValueError("vertices_per_region must be >= 3")
        if self.precision < 0:
            raise ValueError("precision must be >= 0")
        if self.trace_backend not in _TRACE_BACKENDS:
            raise ValueError(
                f"trace_backend must be one of {_TRACE_BACKENDS}, got {self.trace_backend!r}"
            )
        if not 0 <= self.fill_opacity <= 1:
            raise ValueError("fill_opacity must be in [0, 1]")
        if self.bleed_px < 0:
            raise ValueError("bleed_px must be >= 0")
        if self.pl_top_layers < 1:
            raise ValueError("pl_top_layers must be >= 1")
        if self.max_expressions < 1:
            raise ValueError("max_expressions must be >= 1")
        if self.max_vertices < 3:
            raise ValueError("max_vertices must be >= 3")
        if self.max_side < 8:
            raise ValueError("max_side must be >= 8")

    def with_overrides(self, **overrides: Any) -> RunConfig:
        """Return a copy with only the non-``None`` overrides applied."""
        applied = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, **applied)

    def to_metadata_config(self) -> dict[str, Any]:
        """The subset stored in ``metadata.config`` of the IR."""
        data = asdict(self)
        return {
            key: data[key]
            for key in (
                "output_mode",
                "line_threshold",
                "stroke_width",
                "colors",
                "epsilon",
                "tier",
                "vertices_per_region",
                "trace_backend",
                "fill_opacity",
                "bleed_px",
                "pl_top_layers",
                "max_expressions",
                "max_vertices",
                "seed",
            )
        }


def load_config(path: str | Path | None = None) -> RunConfig:
    """Load a YAML config, rejecting unknown keys."""
    if path is None:
        return RunConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping of config keys")
    known = {field.name for field in fields(RunConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"{path}: unknown config keys: {', '.join(unknown)}")
    return RunConfig(**raw)


def resolve_config(
    base: RunConfig | None = None,
    *,
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    """Precedence: CLI overrides > --config YAML > defaults (or supplied base)."""
    cfg = base if base is not None else load_config(config_path)
    return cfg.with_overrides(**(overrides or {}))
