"""Stage 7 — evaluate: metrics, sweeps, report, experiments."""

from __future__ import annotations

from dcomp.evaluate.line_metrics import LineMetrics, compute_line_metrics
from dcomp.evaluate.metrics import Metrics, compute_metrics, metrics_from_paths
from dcomp.evaluate.report import aggregate_rows, generate_report

__all__ = [
    "LineMetrics",
    "Metrics",
    "aggregate_rows",
    "compute_line_metrics",
    "compute_metrics",
    "generate_report",
    "metrics_from_paths",
]
