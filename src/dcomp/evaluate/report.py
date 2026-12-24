"""Generate the report directory (figures, tables, metrics, writeup skeleton)."""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dcomp import __version__

_PALETTE = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _ok_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("status", "ok") == "ok" and row.get("metrics") and row.get("budget")
    ]


def _config_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _config_label(config: dict[str, Any]) -> str:
    parts = [f"k={config.get('colors')}", f"e={config.get('epsilon')}"]
    if "tier" in config:
        parts.append(str(config["tier"]))
    if "vertices" in config:
        parts.append(f"v={config['vertices']}")
    return " ".join(parts)


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _iqr(values: list[float]) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    q1, q3 = np.percentile(np.asarray(values, dtype=np.float64), [25, 75])
    return (float(q1), float(q3))


def _bootstrap_median_ci(values: list[float], n: int = 1000, seed: int = 0) -> dict[str, float]:
    if not values:
        return {"low": float("nan"), "high": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n, len(arr)), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate valid rows per config across images using median + IQR."""
    ok = _ok_rows(rows)
    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ok:
        by_config[_config_key(row["config"])].append(row)
        by_image[str(row["image"])].append(row)

    groups: list[dict[str, Any]] = []
    for key in sorted(by_config):
        group_rows = by_config[key]
        metrics_names = (
            "ssim",
            "ms_ssim",
            "boundary_iou",
            "delta_e_mean",
            "seam_delta_e",
            "frame_ms",
        )
        metrics_summary: dict[str, Any] = {}
        for name in metrics_names:
            vals = [
                float(row["metrics"][name])
                for row in group_rows
                if row["metrics"].get(name) is not None
            ]
            if not vals:
                continue
            q1, q3 = _iqr(vals)
            metrics_summary[name] = {"median": _median(vals), "q1": q1, "q3": q3, "n": len(vals)}
        expressions = [float(row["budget"]["expressions"]) for row in group_rows]
        vertices = [float(row["budget"]["vertices"]) for row in group_rows]
        groups.append(
            {
                "config": group_rows[0]["config"],
                "label": _config_label(group_rows[0]["config"]),
                "n_images": len(group_rows),
                "expressions_median": _median(expressions),
                "vertices_median": _median(vertices),
                "metrics": metrics_summary,
            }
        )

    per_image_medians = [
        _median([float(row["metrics"]["ssim"]) for row in image_rows])
        for image_rows in by_image.values()
        if image_rows
    ]
    return {
        "n_rows": len(rows),
        "n_ok": len(ok),
        "n_images": len(by_image),
        "groups": groups,
        "bootstrap_ssim_median_ci": _bootstrap_median_ci(per_image_medians),
    }


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if not math.isfinite(low) or not math.isfinite(high):
        return []
    if high <= low:
        high = low + 1.0
    return list(np.linspace(low, high, count))


def plot_pareto(
    points: list[dict[str, Any]],
    path: str | Path,
    *,
    title: str,
    x_label: str = "Expressions",
    y_label: str = "SSIM",
) -> Path:
    """Minimal scatter plot drawn with PIL (no matplotlib dependency)."""
    width, height = 1000, 640
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 60, 90
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font(14)
    small = _font(11)
    title_font = _font(20)

    if not points:
        draw.text(
            (margin_left, margin_top), "No valid sweep rows", fill=(120, 0, 0), font=title_font
        )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, format="PNG")
        return target

    xs = [float(p["x"]) for p in points]
    ys = [float(p["y"]) for p in points]
    x_low, x_high = min(xs), max(xs)
    if x_high == x_low:
        pad = max(1.0, abs(x_low) * 0.1)
        x_low, x_high = x_low - pad, x_high + pad
    else:
        pad = (x_high - x_low) * 0.06
        x_low, x_high = x_low - pad, x_high + pad
    y_low = max(0.0, min(ys) - 0.05)
    y_high = min(1.0, max(ys) + 0.05)
    if y_high <= y_low:
        y_high = y_low + 0.1

    def to_px(x: float, y: float) -> tuple[float, float]:
        px = margin_left + (x - x_low) / (x_high - x_low) * (width - margin_left - margin_right)
        py = (
            height
            - margin_bottom
            - (y - y_low) / (y_high - y_low) * (height - margin_top - margin_bottom)
        )
        return px, py

    left, top = margin_left, margin_top
    right = width - margin_right
    bottom = height - margin_bottom
    draw.rectangle([left, top, right, bottom], outline=(40, 40, 40), width=2)

    for tick in _nice_ticks(x_low, x_high):
        px, _ = to_px(tick, y_low)
        draw.line([(px, top), (px, bottom)], fill=(232, 232, 232), width=1)
        draw.text((px - 18, bottom + 8), f"{tick:.3g}", fill=(60, 60, 60), font=small)
    for tick in _nice_ticks(y_low, y_high):
        _, py = to_px(x_low, tick)
        draw.line([(left, py), (right, py)], fill=(232, 232, 232), width=1)
        draw.text((left - 55, py - 7), f"{tick:.3f}", fill=(60, 60, 60), font=small)

    draw.text(((left + right) / 2 - 40, height - 32), x_label, fill=(20, 20, 20), font=font)
    draw.text((14, top - 34), y_label, fill=(20, 20, 20), font=font)
    draw.text((left, 18), title, fill=(20, 20, 20), font=title_font)

    max_vertices = max(float(p.get("size", 1.0)) for p in points) or 1.0
    labels_by_config: dict[str, tuple[int, str]] = {}
    for idx, point in enumerate(points):
        key = str(point.get("key", idx))
        if key not in labels_by_config:
            labels_by_config[key] = (len(labels_by_config), str(point.get("label", key)))
        color = _PALETTE[labels_by_config[key][0] % len(_PALETTE)]
        cx, cy = to_px(float(point["x"]), float(point["y"]))
        radius = 4.0 + 7.0 * math.sqrt(max(0.0, float(point.get("size", 1.0))) / max_vertices)
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=color,
            outline=(20, 20, 20),
            width=1,
        )

    legend_x = left + 12
    legend_y = top + 10
    for _, (idx, label) in sorted(labels_by_config.items(), key=lambda item: item[1][0]):
        if legend_y > bottom - 16:
            break
        color = _PALETTE[idx % len(_PALETTE)]
        draw.rectangle([legend_x, legend_y + 2, legend_x + 10, legend_y + 12], fill=color)
        draw.text((legend_x + 16, legend_y), label, fill=(30, 30, 30), font=small)
        legend_y += 17

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")
    return target


def _aggregate_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _ok_rows(rows):
        by_config[_config_key(row["config"])].append(row)
    points: list[dict[str, Any]] = []
    for key, group in sorted(by_config.items()):
        points.append(
            {
                "key": key,
                "label": _config_label(group[0]["config"]),
                "x": _median([float(row["budget"]["expressions"]) for row in group]),
                "y": _median([float(row["metrics"]["ssim"]) for row in group]),
                "size": _median([float(row["budget"]["vertices"]) for row in group]),
            }
        )
    return points


def _image_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for row in sorted(_ok_rows(rows), key=lambda r: (r["budget"]["expressions"], r["cell"])):
        points.append(
            {
                "key": _config_key(row["config"]),
                "label": _config_label(row["config"]),
                "x": float(row["budget"]["expressions"]),
                "y": float(row["metrics"]["ssim"]),
                "size": float(row["budget"]["vertices"]),
            }
        )
    return points


def _table_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| image | config | expr | vertices | SSIM | MS-SSIM | boundary IoU "
        "| ΔE mean | seam ΔE | frame ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        _ok_rows(rows),
        key=lambda r: (str(r["image"]), r["budget"]["expressions"], r["cell"]),
    ):
        m = row["metrics"]
        lines.append(
            "| {image} | {config} | {expr} | {vertices} | {ssim:.4f} | {ms:.4f} | {biou:.4f} | "
            "{de:.2f} | {seam:.2f} | {frame:.1f} |".format(
                image=Path(str(row["image"])).name,
                config=_config_label(row["config"]),
                expr=row["budget"]["expressions"],
                vertices=row["budget"]["vertices"],
                ssim=m["ssim"],
                ms=m["ms_ssim"],
                biou=m["boundary_iou"],
                de=m["delta_e_mean"],
                seam=m["seam_delta_e"],
                frame=m["frame_ms"],
            )
        )
    if len(lines) == 2:
        lines.append("| _no valid rows_ | | | | | | | | | |")
    return "\n".join(lines) + "\n"


def _qualitative(rows: list[dict[str, Any]], figures_dir: Path) -> dict[str, str]:
    """Compose reference | render side-by-side for the best row per image."""
    best: dict[str, dict[str, Any]] = {}
    for row in _ok_rows(rows):
        image = str(row["image"])
        if image not in best or row["metrics"]["ssim"] > best[image]["metrics"]["ssim"]:
            best[image] = row
    produced: dict[str, str] = {}
    qual_dir = figures_dir / "qualitative"
    for image, row in sorted(best.items()):
        artifacts = row.get("artifacts", {})
        ref_path = artifacts.get("reference")
        render_path = artifacts.get("self") or artifacts.get("desmos")
        if not ref_path or not render_path:
            continue
        if not Path(ref_path).exists() or not Path(render_path).exists():
            continue
        with Image.open(ref_path) as ref_img, Image.open(render_path) as render_img:
            ref_rgb = ref_img.convert("RGB")
            render_rgb = render_img.convert("RGB").resize(ref_rgb.size)
            gap = 12
            canvas = Image.new(
                "RGB",
                (ref_rgb.width * 2 + gap, ref_rgb.height + 28),
                (255, 255, 255),
            )
            canvas.paste(ref_rgb, (0, 28))
            canvas.paste(render_rgb, (ref_rgb.width + gap, 28))
            draw = ImageDraw.Draw(canvas)
            font = _font(14)
            draw.text((6, 6), "reference (00-pre.png)", fill=(20, 20, 20), font=font)
            draw.text(
                (ref_rgb.width + gap + 6, 6),
                f"{'self' if 'self' in artifacts else 'desmos'} render",
                fill=(20, 20, 20),
                font=font,
            )
            qual_dir.mkdir(parents=True, exist_ok=True)
            name = Path(image).stem + ".png"
            target = qual_dir / name
            canvas.save(target, format="PNG")
            produced[image] = f"figures/qualitative/{name}"
    return produced


def _html_index(
    rows: list[dict[str, Any]],
    aggregates: dict[str, Any],
    table_md: str,
    methods_md: str,
    per_image: dict[str, str],
    qualitative: dict[str, str],
) -> str:
    ok = _ok_rows(rows)
    errors = len(rows) - len(ok)
    renderers = sorted({str(row.get("renderer")) for row in ok})
    ci = aggregates["bootstrap_ssim_median_ci"]
    summary_rows = []
    for group in aggregates["groups"]:
        m = group["metrics"]
        ssim_m = m.get("ssim", {})
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(group['label'])}</td>"
            f"<td>{group['n_images']}</td>"
            f"<td>{group['expressions_median']:.1f}</td>"
            f"<td>{group['vertices_median']:.1f}</td>"
            f"<td>{ssim_m.get('median', float('nan')):.4f}</td>"
            f"<td>{ssim_m.get('q1', float('nan')):.4f} – {ssim_m.get('q3', float('nan')):.4f}</td>"
            "</tr>"
        )
    summary_html = "\n".join(summary_rows) or "<tr><td colspan='6'>no valid rows</td></tr>"

    error_note = f" · {errors} error rows" if errors else ""
    renderer_note = html.escape(", ".join(renderers) or "none")
    per_image_html = "\n".join(
        f'<figure><img src="{html.escape(src)}" alt="{html.escape(image)}">'
        f"<figcaption>{html.escape(Path(image).name)}</figcaption></figure>"
        for image, src in per_image.items()
    )
    qual_html = "\n".join(
        f'<figure><img src="{html.escape(src)}" alt="{html.escape(image)}">'
        f"<figcaption>{html.escape(Path(image).name)}</figcaption></figure>"
        for image, src in qualitative.items()
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>dcomp report — {html.escape(__version__)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 1100px;
            margin: 2rem auto; padding: 0 1rem; color: #1f2933; }}
    img {{ max-width: 100%; border: 1px solid #d9e2ec; }}
    figure {{ margin: 1.25rem 0; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.9rem; }}
    th, td {{ border: 1px solid #d9e2ec; padding: 0.4rem 0.55rem; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    pre {{ background: #f5f7fa; padding: 1rem; overflow-x: auto; }}
    .muted {{ color: #627d98; }}
  </style>
</head>
<body>
  <h1>dcomp sweep report</h1>
  <p class="muted">code_version {html.escape(__version__)} · {len(ok)} valid rows
  {error_note} · renderers: {renderer_note}</p>

  <h2>Pareto figure (SSIM vs expressions; marker size = vertices)</h2>
  <figure><img src="figures/pareto.png" alt="Pareto scatter"></figure>
  <p>Bootstrap 95% CI on the median across images: [{ci["low"]:.4f}, {ci["high"]:.4f}].</p>

  <h2>Aggregate by config (median, IQR across images)</h2>
  <table>
    <thead><tr><th>config</th><th>n images</th><th>expressions (med)</th>
    <th>vertices (med)</th><th>SSIM (med)</th><th>SSIM IQR</th></tr></thead>
    <tbody>
{summary_html}
    </tbody>
  </table>

  <h2>Per-image Pareto</h2>
  {per_image_html or "<p>No per-image figures.</p>"}

  <h2>Qualitative (reference vs best render)</h2>
  {qual_html or "<p>No render artifacts available for qualitative figures.</p>"}

  <h2>Config table</h2>
  <pre>{html.escape(table_md)}</pre>

  <h2>Methods</h2>
  <pre>{html.escape(methods_md)}</pre>
</body>
</html>
"""


def generate_report(
    rows: list[dict[str, Any]],
    out_dir: str | Path = "report",
    *,
    e2_result: dict[str, Any] | None = None,
) -> Path:
    """Write report/ with figures, tables, metrics.json, methods and index.html."""
    target = Path(out_dir)
    figures = target / "figures"
    per_image_dir = figures / "per-image"
    figures.mkdir(parents=True, exist_ok=True)
    per_image_dir.mkdir(parents=True, exist_ok=True)

    aggregates = aggregate_rows(rows)
    table_md = _table_markdown(rows)
    e2_lines: list[str] = []
    if e2_result:
        e2_r = e2_result.get("pearson_r")
        e2_r_text = f"{float(e2_r):.4f}" if e2_r is not None else "nan"
        e2_lines = [
            f"- E2 self-render agreement: Pearson r = {e2_r_text} over "
            f"{e2_result.get('n_matched', 0)} matched configs "
            f"(threshold {e2_result.get('threshold', 0.95)}, "
            f"passed={e2_result.get('passed')})",
            f"- E2 decision: {e2_result.get('decision', '')}",
        ]
    methods_md = "\n".join(
        [
            "# Methods",
            "",
            f"- code_version: {__version__}",
            f"- rows: {aggregates['n_rows']} total, {aggregates['n_ok']} valid",
            f"- images: {aggregates['n_images']}",
            f"- renderers: {', '.join(sorted({str(r.get('renderer')) for r in _ok_rows(rows)}))}",
            "- pipeline: preprocess -> quantize -> trace -> fit -> assemble -> emit -> render",
            "- reference image: out/00-pre.png (preprocessed, composited over white)",
            "- primary metric: SSIM (skimage, 11x11 Gaussian window, data_range=255)",
            "- secondary: MS-SSIM (weighted scales), boundary IoU (Canny edges dilated 2px),",
            "  CIEDE2000 mean over flat interiors, seam ΔE on reference edges, frame ms",
            "- aggregation: median + IQR across images; bootstrap 95% CI (n=1000, seed=0)",
            "- seeds are fixed in every cell; each row's cell hash covers image hash, config,",
            "  renderer and code_version",
            *e2_lines,
            "",
            "## Threats to validity",
            "- Screenshot resolution is forced to the preprocessed reference size.",
            "- Reference is composited over white; Desmos background is white.",
            "- Self-render is a fast proxy; only Desmos screenshots are ground truth (E2 gate).",
            "- Samples are the pre-registered M0 corpus; report all images, never cherry-pick.",
            "- Expression counts come from the emitted IR budget, not from Desmos getState() yet.",
        ]
    )

    plot_pareto(
        _aggregate_points(rows),
        figures / "pareto.png",
        title=f"dcomp Pareto — {aggregates['n_images']} image(s), {aggregates['n_ok']} rows",
    )

    per_image: dict[str, str] = {}
    images = sorted({str(row["image"]) for row in _ok_rows(rows)})
    for image in images:
        image_rows = [row for row in rows if str(row.get("image")) == image]
        name = Path(image).stem + ".png"
        plot_pareto(
            _image_points(image_rows),
            per_image_dir / name,
            title=f"{Path(image).name} — self/desmos sweep",
            x_label="Expressions (this config)",
        )
        per_image[image] = f"figures/per-image/{name}"

    qualitative = _qualitative(rows, figures)
    metrics_payload = {
        "code_version": __version__,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aggregates": aggregates,
        "rows": rows,
    }
    (target / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (target / "table-configs.md").write_text(table_md, encoding="utf-8")
    (target / "table-ablation.md").write_text(
        "# Ablation\n\n_Not available yet (M4/E8)._ \n", encoding="utf-8"
    )
    (target / "methods.md").write_text(methods_md + "\n", encoding="utf-8")
    (target / "index.html").write_text(
        _html_index(rows, aggregates, table_md, methods_md, per_image, qualitative),
        encoding="utf-8",
    )
    return target / "index.html"
