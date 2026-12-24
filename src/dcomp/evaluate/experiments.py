"""Experiment helpers for E1 (expression capability) and E2 (renderer agreement)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dcomp.evaluate.sweep import load_sweep_rows
from dcomp.render.desmos_api import render_desmos_html


def _circle_points_latex(count: int) -> str:
    return ",".join(
        f"\\left({2 * math.cos(2 * math.pi * i / count):.3f},"
        f"{2 * math.sin(2 * math.pi * i / count):.3f}\\right)"
        for i in range(count)
    )


def _expr(expr_id: str, latex: str) -> dict[str, Any]:
    return {"id": expr_id, "latex": latex}


def e1_candidates() -> list[dict[str, Any]]:
    """Twelve hand-written candidate expressions for E1."""
    tri = "\\left(0,0\\right),\\left(2,0\\right),\\left(1,2\\right)"
    tri2 = "\\left(3,3\\right),\\left(4,3\\right),\\left(3,4\\right)"
    return [
        {
            "name": "polygon_flat_points",
            "description": "Canonical polygon with flat point arguments (M1 single-ring form).",
            "expressions": [_expr("e", f"\\operatorname{{polygon}}\\left({tri}\\right)")],
        },
        {
            "name": "polygon_single_point_list",
            "description": "polygon(L) where L is one list of points.",
            "expressions": [
                _expr("e", f"\\operatorname{{polygon}}\\left(\\left[{tri}\\right]\\right)")
            ],
        },
        {
            "name": "polygon_closed_explicit",
            "description": "Polygon with the first point repeated (is implicit closing enough?).",
            "expressions": [
                _expr(
                    "e",
                    f"\\operatorname{{polygon}}\\left({tri},\\left(0,0\\right)\\right)",
                )
            ],
        },
        {
            "name": "polygon_multi_lists",
            "description": "Two point lists in one polygon expression (M1 multi-ring form).",
            "expressions": [
                _expr(
                    "e",
                    f"\\operatorname{{polygon}}\\left(\\left[{tri}\\right],\\left[{tri2}\\right]\\right)",
                )
            ],
        },
        {
            "name": "polygon_list_200",
            "description": "Single 200-vertex point-list polygon.",
            "expressions": [
                _expr(
                    "e",
                    f"\\operatorname{{polygon}}\\left(\\left[{_circle_points_latex(200)}\\right]\\right)",
                )
            ],
        },
        {
            "name": "polygon_list_400",
            "description": "Single 400-vertex point-list polygon.",
            "expressions": [
                _expr(
                    "e",
                    f"\\operatorname{{polygon}}\\left(\\left[{_circle_points_latex(400)}\\right]\\right)",
                )
            ],
        },
        {
            "name": "function_sinusoid_batched",
            "description": "y=sin(x)+[0,1,2] — list-broadcast function plot.",
            "expressions": [_expr("e", "y=\\sin\\left(x\\right)+\\left[0,1,2\\right]")],
        },
        {
            "name": "parametric_single_power_cubic",
            "description": "One parametric cubic in power basis with restriction.",
            "expressions": [
                _expr(
                    "e",
                    "\\left(-0.412t^{3}+1.204t^{2}-0.905t+2.5,"
                    "1.1t^{3}-2.7t^{2}+0.6t-4.0\\right)\\left\\{0\\le t\\le1\\right\\}",
                )
            ],
        },
        {
            "name": "parametric_cubic_list_points",
            "description": "Point lists P0..P3 with list-batched power-basis parametric cubic.",
            "expressions": [
                _expr("P_0", "\\left[\\left(0,0\\right),\\left(3,3\\right)\\right]"),
                _expr("P_1", "\\left[\\left(1,2\\right),\\left(4,2\\right)\\right]"),
                _expr("P_2", "\\left[\\left(4,1\\right),\\left(5,4\\right)\\right]"),
                _expr("P_3", "\\left[\\left(5,0\\right),\\left(6,3\\right)\\right]"),
                _expr(
                    "e",
                    "\\left(P_0.x\\left(1-t\\right)^{3}+3P_1.x\\left(1-t\\right)^{2}t"
                    "+3P_2.x\\left(1-t\\right)t^{2}+P_3.xt^{3},"
                    "P_0.y\\left(1-t\\right)^{3}+3P_1.y\\left(1-t\\right)^{2}t"
                    "+3P_2.y\\left(1-t\\right)t^{2}+P_3.yt^{3}\\right)"
                    "\\left\\{0\\le t\\le1\\right\\}",
                ),
            ],
        },
        {
            "name": "parametric_line_power",
            "description": "Simple parametric line with domain restriction.",
            "expressions": [
                _expr(
                    "e",
                    "\\left(t,2t-1\\right)\\left\\{0\\le t\\le1\\right\\}",
                )
            ],
        },
        {
            "name": "point_cloud_two_lists",
            "description": "Point cloud from two coordinate lists.",
            "expressions": [
                _expr(
                    "e",
                    "\\left(\\left[0,1,2\\right],\\left[1,2,1\\right]\\right)",
                )
            ],
        },
        {
            "name": "polygon_inequality",
            "description": "Filled inequality region as an alternative fill primitive.",
            "expressions": [_expr("e", "y<2-x\\left\\{x>0\\right\\}\\left\\{y>0\\right\\}")],
        },
    ]


def _e1_html(expressions: list[dict[str, Any]], api_key: str) -> str:
    payload = json.dumps(expressions, ensure_ascii=False).replace("</", "<\\/")
    key = html.escape(api_key, quote=True)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html,body{{margin:0;height:100%;background:#fff}} #calc{{width:100%;height:100vh}}
</style></head><body>
<div id="calc"></div>
<script src="https://www.desmos.com/api/v1.11/calculator.js?apiKey={key}"></script>
<script>
const EXPRESSIONS = {payload};
window.__EXPRESSIONS__ = EXPRESSIONS;
window.__RENDER_DONE__ = false;
if (window.Desmos) {{
  const calc = Desmos.GraphingCalculator(document.getElementById("calc"), {{
    expressions: false, settingsMenu: false, border: false, lockViewport: true
  }});
  calc.setMathBounds({{left:-5, right:5, bottom:-5, top:5}});
  calc.setExpressions(EXPRESSIONS);
  window.__CALC__ = calc;
  window.__RENDER_DONE__ = true;
}}
</script></body></html>
"""


def _ink_fraction(path: Path) -> float:
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB"))
    non_white = np.any(arr < 250, axis=2)
    return float(non_white.mean())


def run_e1(
    output_dir: str | Path,
    *,
    api_key: str | None,
    width: int = 500,
    height: int = 500,
    timeout_ms: int = 30_000,
) -> dict[str, Any]:
    """Render each E1 candidate in Desmos and record screenshots + ink fraction."""
    if not api_key:
        raise RuntimeError("E1 needs a Desmos API key (pass --api-key or set DESMOS_API_KEY)")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for candidate in e1_candidates():
        name = str(candidate["name"])
        screenshot = out / f"{name}.png"
        entry: dict[str, Any] = {
            "name": name,
            "description": candidate["description"],
            "expressions": candidate["expressions"],
            "screenshot": str(screenshot),
        }
        try:
            render_desmos_html(
                _e1_html(candidate["expressions"], api_key),
                screenshot,
                width=width,
                height=height,
                api_key=api_key,
                timeout_ms=timeout_ms,
            )
            entry["ok"] = True
            entry["ink_fraction"] = _ink_fraction(screenshot)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not abort E1
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
    payload = {
        "experiment": "E1",
        "width": width,
        "height": height,
        "candidates": results,
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def e2_agreement(
    self_rows: list[dict[str, Any]],
    desmos_rows: list[dict[str, Any]],
    *,
    min_configs: int = 30,
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Correlate self-render SSIM with Desmos-render SSIM across matched cells."""

    # Cell hashes include renderer, so match on image + config instead.
    def key(row: dict[str, Any]) -> str:
        return json.dumps(
            {
                "image": str(row.get("image")),
                "config": row.get("config", {}),
                "code_version": row.get("code_version"),
            },
            sort_keys=True,
        )

    self_by_key = {
        key(row): float(row["metrics"]["ssim"])
        for row in self_rows
        if row.get("status", "ok") == "ok" and row.get("metrics")
    }
    desmos_by_key = {
        key(row): float(row["metrics"]["ssim"])
        for row in desmos_rows
        if row.get("status", "ok") == "ok" and row.get("metrics")
    }
    common = sorted(set(self_by_key) & set(desmos_by_key))
    pairs = [(self_by_key[k], desmos_by_key[k]) for k in common]
    n = len(pairs)
    if n >= 2:
        xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
        if float(xs.std()) == 0.0 or float(ys.std()) == 0.0:
            r = float("nan")
        else:
            r = float(np.corrcoef(xs, ys)[0, 1])
    else:
        r = float("nan")
    passed = bool(n >= min_configs and math.isfinite(r) and r >= threshold)
    return {
        "experiment": "E2",
        "n_matched": n,
        "min_configs": min_configs,
        "threshold": threshold,
        "pearson_r": r,
        "passed": passed,
        "decision": "self-render allowed" if passed else "self-render banned from reported numbers",
        "pairs": [{"self_ssim": a, "desmos_ssim": b} for a, b in pairs],
    }


def e2_from_files(
    self_path: str | Path,
    desmos_path: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return e2_agreement(load_sweep_rows(self_path), load_sweep_rows(desmos_path), **kwargs)
