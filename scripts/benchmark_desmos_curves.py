#!/usr/bin/env python3
"""Benchmark how Desmos plotting time scales with the number of cubic curves.

Phase 1: find the rough curve-count point where the graph starts to feel slow.
Requires ``playwright`` + a browser and a Desmos API key (env/.env or --api-key).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dcomp.emit.strokes import emit_stroke_document, render_stroke_viewer_html
from dcomp.env import load_dotenv
from dcomp.ir.strokes import StrokeDocument


def parse_counts(raw: str) -> list[int]:
    counts = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    if not counts or min(counts) < 1:
        raise ValueError("--counts must be a comma-separated list of positive ints")
    return counts


def make_curve_doc(count: int, *, width: int = 900, height: int = 600) -> StrokeDocument:
    """Create ``count`` span-like beziers spread over an image."""
    strokes: list[list[list[float]]] = []
    cols = max(1, int(count**0.5))
    rows = max(1, (count + cols - 1) // cols)
    margin_x, margin_y = 24.0, 20.0
    cell_w = (width - 2 * margin_x) / cols
    cell_h = (height - 2 * margin_y) / rows
    for i in range(count):
        r, c = divmod(i, cols)
        x0 = margin_x + c * cell_w + 0.18 * cell_w
        x3 = margin_x + (c + 1) * cell_w - 0.18 * cell_w
        y = margin_y + (r + 0.5) * cell_h
        amp = 0.28 * cell_h * (1 if (i % 2 == 0) else -1)
        c1 = [x0 + (x3 - x0) / 3, max(1.0, min(height - 2.0, y + amp))]
        c2 = [x0 + 2 * (x3 - x0) / 3, max(1.0, min(height - 2.0, y - amp))]
        strokes.append([[x0, y], c1, c2, [x3, y]])
    return StrokeDocument.from_strokes(strokes, image_width=width, image_height=height)


def measure_count(
    count: int,
    *,
    api_key: str,
    width: int,
    height: int,
    timeout_ms: int,
) -> dict[str, float | int]:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    doc = make_curve_doc(count, width=width, height=height)
    emitted = emit_stroke_document(doc)
    page_html = render_stroke_viewer_html(doc, emitted, api_key=api_key)

    with sync_playwright() as p:
        browser = None
        last_error: Exception | None = None
        for launch_kwargs in (
            {"headless": True, "args": ["--no-sandbox"]},
            {"headless": True, "channel": "chrome", "args": ["--no-sandbox"]},
            {"headless": True, "channel": "chromium", "args": ["--no-sandbox"]},
        ):
            try:
                browser = p.chromium.launch(**launch_kwargs)
                break
            except PlaywrightError as exc:
                last_error = exc
        if browser is None:
            raise RuntimeError(f"could not launch a Chromium browser: {last_error}") from last_error
        try:
            context = browser.new_context(
                viewport={"width": width, "height": height}, device_scale_factor=1
            )
            page = context.new_page()
            started = time.perf_counter()
            page.set_content(page_html, wait_until="load", timeout=timeout_ms)
            page.wait_for_function("() => window.__RENDER_DONE__ === true", timeout=timeout_ms)
            load_ms = (time.perf_counter() - started) * 1000.0
            # Give initial Desmos draw time before measuring an update.
            page.wait_for_timeout(500)
            update = page.evaluate(
                """() => {
                    const t0 = performance.now();
                    window.__CALC__.setExpressions(window.__EXPRESSIONS__);
                    return performance.now() - t0;
                }"""
            )
            page.evaluate(
                "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
            )
            shot_started = time.perf_counter()
            page.screenshot(
                path="/tmp/opencode/desmos_curve_benchmark.png",
                clip={"x": 0, "y": 0, "width": width, "height": height},
                timeout=timeout_ms,
            )
            shot_ms = (time.perf_counter() - shot_started) * 1000.0
        finally:
            browser.close()
    return {
        "curves": int(count),
        "load_ms": round(load_ms, 2),
        "set_expressions_call_ms": round(float(update), 2),
        "post_update_screenshot_ms": round(shot_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default="10,25,50,100,200,400")
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--timeout-ms", type=int, default=60_000)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--out", type=Path, default=Path("out/desmos_curve_benchmark.json"))
    args = parser.parse_args()
    load_dotenv()
    api_key = args.api_key or os.environ.get("DESMOS_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: DESMOS_API_KEY is required (env/.env or --api-key)")
    counts = parse_counts(args.counts)
    rows: list[dict[str, float | int]] = []
    for count in counts:
        row = measure_count(
            count,
            api_key=api_key,
            width=args.width,
            height=args.height,
            timeout_ms=args.timeout_ms,
        )
        rows.append(row)
        print(
            f"curves={row['curves']:4d} load_ms={row['load_ms']:8.1f} "
            f"setExpressions_call_ms={row['set_expressions_call_ms']:8.1f} "
            f"screenshot_ms={row['post_update_screenshot_ms']:8.1f}",
            flush=True,
        )

    def first_over(limit_ms: float) -> int | None:
        for row in rows:
            if float(row["set_expressions_call_ms"]) > limit_ms:
                return int(row["curves"])
        return None

    payload = {
        "viewport": {"width": args.width, "height": args.height},
        "rows": rows,
        "lag_heuristic": {
            "metric": "set_expressions_call_ms (synchronous UI-thread blocking time)",
            "note": (
                "post-update screenshot time is not a full paint metric; the "
                "blocking setExpressions call is the actionable lag indicator"
            ),
            "threshold_ms": 250.0,
            "first_slow_count": first_over(250.0),
            "clear_lag_threshold_ms": 500.0,
            "first_clear_lag_count": first_over(500.0),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
