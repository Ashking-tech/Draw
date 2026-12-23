"""Pipeline configuration.

Defaults are placeholders from the spec until the M2/M3 sweeps justify them.
Every default that survives into the report must cite its experiment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

import yaml

Tier = Literal["polygon", "polyline", "curve"]
TraceBackend = Literal["potrace", "contour"]

_TIERS: tuple[str, ...] = ("polygon", "polyline", "curve")
_TRACE_BACKENDS: tuple[str, ...] = ("potrace", "contour")


@dataclass(frozen=True)
class RunConfig:
    """Single configuration object for one pipeline run."""

    colors: int = 12
    epsilon: float = 1.0
    tier: Tier = "polygon"
    vertices_per_region: int = 48
    precision: int = 3
    seed: int = 0
    trace_backend: TraceBackend = "potrace"
    fill_opacity: float = 0.9
    max_side: int = 640

    def __post_init__(self) -> None:
        if self.colors < 2:
            raise ValueError("colors must be >= 2")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be > 0")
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
                "colors",
                "epsilon",
                "tier",
                "vertices_per_region",
                "trace_backend",
                "fill_opacity",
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
