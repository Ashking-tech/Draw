"""Small CNN encoder + 10-query transformer decoder for patch strokes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class StrokeModelConfig:
    patch_size: int = 64
    max_strokes: int = 10
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.0
    in_channels: int = 1
    architecture: str = "v1"

    def __post_init__(self) -> None:
        if self.architecture not in ("v1", "v2"):
            raise ValueError(f"unknown architecture {self.architecture!r}")
        divisor = 8 if self.architecture == "v1" else 4
        if self.patch_size < 16 or self.patch_size % divisor != 0:
            raise ValueError(
                f"patch_size must be >= 16 and divisible by {divisor} for {self.architecture}"
            )
        if not 1 <= self.max_strokes <= 32:
            raise ValueError("max_strokes must be in [1, 32]")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class StrokePredictor(nn.Module):
    """Predict up to 10 cubic Bézier strokes from a single-channel line map.

    Input: ``(B, 1, S, S)`` line coverage in ``[0, 1]``.
    Output dict:
      - ``points``: ``(B, K, 4, 2)`` coordinates in ``[0, 1]`` (patch space).
      - ``exist_logits``: ``(B, K)`` existence logits.
    """

    def __init__(self, config: StrokeModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or StrokeModelConfig()
        cfg = self.config
        self.architecture = cfg.architecture
        if self.architecture == "v1":
            grid = cfg.patch_size // 8
            self.encoder = nn.Sequential(
                nn.Conv2d(cfg.in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.Conv2d(128, cfg.d_model, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, cfg.d_model),
                nn.GELU(),
            )
        else:
            # Higher-resolution encoder: stride-4 tokens (16x16 for 64px).
            grid = cfg.patch_size // 4
            self.encoder_v2 = nn.Sequential(
                nn.Conv2d(cfg.in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.Conv2d(128, cfg.d_model, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, cfg.d_model),
                nn.GELU(),
            )
        self.grid_size = grid
        self.pos_embed = nn.Parameter(torch.randn(1, grid * grid, cfg.d_model) * 0.02)
        self.query_embed = nn.Parameter(torch.randn(cfg.max_strokes, cfg.d_model) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.n_layers)
        self.output_norm = nn.LayerNorm(cfg.d_model)
        if self.architecture == "v1":
            self.head = nn.Linear(cfg.d_model, 8 + 1)
        else:
            self.head = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, 8 + 1),
            )

    def forward(self, line_map: torch.Tensor) -> dict[str, torch.Tensor]:
        if line_map.ndim != 4:
            raise ValueError(f"line_map must be (B, C, H, W); got shape {tuple(line_map.shape)}")
        batch, channels, height, width = line_map.shape
        if channels != self.config.in_channels:
            raise ValueError(f"expected {self.config.in_channels} input channels; got {channels}")
        if (height, width) != (self.config.patch_size, self.config.patch_size):
            raise ValueError(
                f"expected {self.config.patch_size}x{self.config.patch_size} input; "
                f"got {height}x{width}"
            )
        features = (
            self.encoder(line_map) if self.architecture == "v1" else self.encoder_v2(line_map)
        )
        tokens = features.flatten(2).transpose(1, 2)
        if tokens.shape[1] != self.pos_embed.shape[1]:
            raise RuntimeError(
                f"encoder produced {tokens.shape[1]} tokens, expected {self.pos_embed.shape[1]}"
            )
        memory = tokens + self.pos_embed
        queries = self.query_embed.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.decoder(queries, memory)
        raw = self.head(self.output_norm(decoded))
        points = torch.sigmoid(raw[..., :8]).reshape(batch, self.config.max_strokes, 4, 2)
        exist_logits = raw[..., 8]
        return {"points": points, "exist_logits": exist_logits}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "patch_size": self.config.patch_size,
            "max_strokes": self.config.max_strokes,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "n_layers": self.config.n_layers,
            "dim_feedforward": self.config.dim_feedforward,
            "dropout": self.config.dropout,
            "in_channels": self.config.in_channels,
            "architecture": self.config.architecture,
        }


__all__ = ["StrokeModelConfig", "StrokePredictor"]
