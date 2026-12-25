"""Orchestration: stage order, artifact writing, timing (M1 end-to-end)."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from dcomp.assemble import assemble_document
from dcomp.config import RunConfig
from dcomp.emit import EmitResult, emit_document, render_viewer_html
from dcomp.fit import fit_regions
from dcomp.ir import Document, save_document
from dcomp.preprocess.resize import preprocess_image
from dcomp.quantize.kmeans import QuantizeResult, quantize
from dcomp.render.selfrender import save_self_render
from dcomp.trace import trace_line_regions, trace_regions
from dcomp.trace.base import save_regions


@dataclass
class RunResult:
    out_dir: Path
    document: Document
    emit_result: EmitResult
    timings_ms: dict[str, float]
    warnings: list[str]

    @property
    def document_path(self) -> Path:
        return self.out_dir / "04-graph.json"

    @property
    def graph_text_path(self) -> Path:
        return self.out_dir / "graph.txt"

    @property
    def viewer_path(self) -> Path:
        return self.out_dir / "viewer.html"

    @property
    def self_render_path(self) -> Path:
        return self.out_dir / "render-self.png"


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


def _write_labels_png(result: QuantizeResult, path: Path) -> None:
    height, width = result.labels.shape
    image = Image.new("P", (width, height))
    palette: list[int] = []
    for hex_color in result.palette_hex:
        value = hex_color.lstrip("#")
        palette.extend(int(value[i : i + 2], 16) for i in (0, 2, 4))
    palette.extend([0] * (768 - len(palette)))
    image.putpalette(palette)
    image.putdata(result.labels.reshape(-1).tolist())
    image.save(path, format="PNG")


def _write_palette_json(result: QuantizeResult, path: Path) -> None:
    entries = [
        {
            "hex": hex_color,
            "lab": [float(v) for v in result.palette_lab[idx]],
            "area_px": int(result.palette_area_px[idx]),
        }
        for idx, hex_color in enumerate(result.palette_hex)
    ]
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")


def overlay_data_uri(path: str | Path) -> str:
    source = Path(path)
    mime = mimetypes.guess_type(source.name)[0] or "image/png"
    encoded = base64.b64encode(source.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _run_line_pipeline(
    source: Path,
    out: Path,
    cfg: RunConfig,
    *,
    raw_sha: str,
    api_key: str | None,
    overlay_image: str | Path | None,
    source_path_label: str | None,
    timings: dict[str, float],
    warnings: list[str],
) -> RunResult:
    """M4.0 classic line-art branch: preprocess -> line mask -> trace -> fit -> emit."""
    start = time.perf_counter()
    with Image.open(source) as opened:
        pre_image = preprocess_image(opened, max_side=cfg.max_side)
    pre_image.save(out / "00-pre.png", format="PNG")
    timings["preprocess"] = _ms(start)
    width_px, height_px = pre_image.size
    rgb = np.asarray(pre_image, dtype=np.uint8)

    start = time.perf_counter()
    traced, line_mask, line_warnings = trace_line_regions(
        rgb,
        threshold=cfg.line_threshold,
        backend=cfg.trace_backend,
    )
    warnings.extend(line_warnings)
    Image.fromarray((line_mask.astype(np.uint8) * 255), mode="L").save(
        out / "01-line-mask.png", format="PNG"
    )
    save_regions(traced, out / "02-regions.json")
    timings["trace"] = _ms(start)

    start = time.perf_counter()
    fitted, fit_warnings = fit_regions(
        traced,
        tier="curve",
        epsilon=cfg.epsilon,
        vertices_per_region=cfg.vertices_per_region,
        bleed_px=0.0,
    )
    warnings.extend(fit_warnings)
    if not fitted:
        warnings.append("line fit: all rings dropped; using traced rings")
        fitted = traced
    save_regions(fitted, out / "03-regions.json")
    timings["fit"] = _ms(start)

    start = time.perf_counter()
    doc = assemble_document(
        fitted,
        source_path=source_path_label or str(source),
        source_sha256=raw_sha,
        width_px=width_px,
        height_px=height_px,
        config=cfg,
        timings_ms=timings,
        warnings=warnings,
    )
    doc.metadata.config["tier"] = "line"
    timings["assemble"] = _ms(start)

    start = time.perf_counter()
    emit_result = emit_document(
        doc,
        tier="line",
        precision=cfg.precision,
        top_layers=cfg.pl_top_layers,
    )
    timings["emit"] = _ms(start)
    if (
        emit_result.budget.expressions > cfg.max_expressions
        or emit_result.budget.vertices > cfg.max_vertices
    ):
        raise ValueError(
            "budget exceeds hard caps: "
            f"expressions={emit_result.budget.expressions} (cap {cfg.max_expressions}), "
            f"vertices={emit_result.budget.vertices} (cap {cfg.max_vertices})"
        )
    doc.budget = emit_result.budget

    start = time.perf_counter()
    save_self_render(doc, out / "render-self.png")
    timings["render"] = _ms(start)
    doc.metadata.stage_timings_ms = dict(timings)

    save_document(doc, out / "04-graph.json")
    (out / "graph.txt").write_text(emit_result.text, encoding="utf-8")

    resolved_key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
    overlay_uri = overlay_data_uri(overlay_image) if overlay_image is not None else None
    viewer_html = render_viewer_html(
        doc,
        emit_result.expressions,
        api_key=resolved_key,
        overlay_data_uri=overlay_uri,
    )
    (out / "viewer.html").write_text(viewer_html, encoding="utf-8")

    return RunResult(
        out_dir=out,
        document=doc,
        emit_result=emit_result,
        timings_ms=timings,
        warnings=warnings,
    )


def run_pipeline(
    image_path: str | Path,
    out_dir: str | Path = "out",
    config: RunConfig | None = None,
    *,
    api_key: str | None = None,
    overlay_image: str | Path | None = None,
    source_path_label: str | None = None,
) -> RunResult:
    """Run preprocess -> (line art | fill) pipeline -> emit."""
    cfg = config or RunConfig()
    source = Path(image_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = source.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    if cfg.output_mode == "line":
        return _run_line_pipeline(
            source,
            out,
            cfg,
            raw_sha=source_sha,
            api_key=api_key,
            overlay_image=overlay_image,
            source_path_label=source_path_label,
            timings=timings,
            warnings=warnings,
        )

    start = time.perf_counter()
    with Image.open(source) as opened:
        pre_image = preprocess_image(opened, max_side=cfg.max_side)
    pre_image.save(out / "00-pre.png", format="PNG")
    timings["preprocess"] = _ms(start)
    width_px, height_px = pre_image.size

    start = time.perf_counter()
    q_result = quantize(
        np.asarray(pre_image, dtype=np.uint8),
        k=cfg.colors,
        seed=cfg.seed,
    )
    _write_labels_png(q_result, out / "01-labels.png")
    _write_palette_json(q_result, out / "01-palette.json")
    timings["quantize"] = _ms(start)

    start = time.perf_counter()
    traced, trace_warnings = trace_regions(
        q_result.labels,
        q_result.palette_lab,
        q_result.palette_hex,
        backend=cfg.trace_backend,
    )
    warnings.extend(trace_warnings)
    save_regions(traced, out / "02-regions.json")
    timings["trace"] = _ms(start)

    start = time.perf_counter()
    fitted, fit_warnings = fit_regions(
        traced,
        tier=cfg.tier,
        epsilon=cfg.epsilon,
        vertices_per_region=cfg.vertices_per_region,
        bleed_px=cfg.bleed_px,
    )
    warnings.extend(fit_warnings)
    save_regions(fitted, out / "03-regions.json")
    timings["fit"] = _ms(start)

    start = time.perf_counter()
    doc = assemble_document(
        fitted,
        source_path=source_path_label or str(source),
        source_sha256=source_sha,
        width_px=width_px,
        height_px=height_px,
        config=cfg,
        timings_ms=timings,
        warnings=warnings,
    )
    timings["assemble"] = _ms(start)

    start = time.perf_counter()
    emit_result = emit_document(
        doc,
        tier=cfg.tier,
        precision=cfg.precision,
        top_layers=cfg.pl_top_layers,
    )
    if (
        emit_result.budget.expressions > cfg.max_expressions
        or emit_result.budget.vertices > cfg.max_vertices
    ):
        warnings.append(
            f"emit: tier {cfg.tier} budget expressions={emit_result.budget.expressions} "
            f"vertices={emit_result.budget.vertices} exceeds caps "
            f"({cfg.max_expressions}, {cfg.max_vertices})"
        )
        if cfg.tier != "polygon":
            fallback = emit_document(doc, tier="polygon", precision=cfg.precision)
            warnings.append(
                "emit: fell back to tier polygon to respect hard caps "
                f"(expressions={fallback.budget.expressions}, "
                f"vertices={fallback.budget.vertices})"
            )
            emit_result = fallback
            # Keep IR metadata, graph.txt and self-render aligned with the
            # tier that actually ships after the fallback.
            doc.metadata.config["tier"] = "polygon"
        if (
            emit_result.budget.expressions > cfg.max_expressions
            or emit_result.budget.vertices > cfg.max_vertices
        ):
            raise ValueError(
                "budget exceeds hard caps: "
                f"expressions={emit_result.budget.expressions} (cap {cfg.max_expressions}), "
                f"vertices={emit_result.budget.vertices} (cap {cfg.max_vertices})"
            )
    timings["emit"] = _ms(start)
    doc.budget = emit_result.budget

    start = time.perf_counter()
    save_self_render(doc, out / "render-self.png")
    timings["render"] = _ms(start)
    doc.metadata.stage_timings_ms = dict(timings)

    save_document(doc, out / "04-graph.json")
    (out / "graph.txt").write_text(emit_result.text, encoding="utf-8")

    resolved_key = api_key if api_key is not None else os.environ.get("DESMOS_API_KEY")
    overlay_uri = overlay_data_uri(overlay_image) if overlay_image is not None else None
    viewer_html = render_viewer_html(
        doc,
        emit_result.expressions,
        api_key=resolved_key,
        overlay_data_uri=overlay_uri,
    )
    (out / "viewer.html").write_text(viewer_html, encoding="utf-8")

    return RunResult(
        out_dir=out,
        document=doc,
        emit_result=emit_result,
        timings_ms=timings,
        warnings=warnings,
    )
