# 2026-12-24 — M2 measurement harness

**Objective.** Implement M2: self-render and Desmos renderer, fidelity metrics,
resumable sweep harness, report generator, E1/E2 experiment runners, CLI
commands, tests, and a local self-render sweep/report. Live Desmos E1/E2 and the
real-Desmos M2 gate require a key not present in this environment.

**Environment.**
- Linux, working dir `/home/ashking/Projects/draw`
- `.venv` Python 3.14.10; `potrace` at `/usr/bin/potrace`
- `DESMOS_API_KEY` unset; `playwright` not installed at time of run

**What changed.**
- `render/selfrender.py` — OpenCV `fillPoly`/`polylines` over IR layers in z
  order, honoring `fillOpacity`/`opacity` with subpixel `shift=4` and alpha
  compositing onto white. `render_self()`, `render_self_array()`,
  `save_self_render()`.
- `render/desmos_api.py` — Playwright headless launch (bundled Chromium first,
  then system `chrome`/`chromium` fallback), viewport set to reference size,
  viewer HTML loaded, waits for `window.__RENDER_DONE__` + two RAFs, screenshots
  clipped to reference dimensions, asserts output size. Clear errors for
  missing key / missing playwright / placeholder HTML.
- `evaluate/metrics.py` — SSIM (skimage 11×11 Gaussian, `data_range=255`),
  MS-SSIM (weighted multi-scale SSIM approximation), boundary IoU (Canny edge
  maps dilated 2px), CIEDE2000 mean ΔE over flat interiors, seam ΔE on
  reference edges. `compute_metrics()` returns `Metrics`.
- `evaluate/sweep.py` — `SweepSpec`, SHA-256 cell hash covering image bytes,
  config, renderer, max_side/precision and `code_version`; `run_cell()`,
  `run_sweep()` append-only JSONL with resume by cell hash; ProcessPoolExecutor
  up to `workers` (CLI caps Desmos at 4) with optional worker api key init;
  error rows are recorded (`status: "error"`); YAML grid loader and expansion.
- `evaluate/report.py` — pure-PIL Pareto scatter (no matplotlib dependency:
  SSIM vs expressions, marker size = vertices) + per-image figures +
  qualitative reference/render composites + `metrics.json` with medians/IQR
  across images and bootstrap 95% CI (n=1000) + `table-configs.md`,
  `table-ablation.md`, `methods.md`, `index.html`.
- `evaluate/experiments.py` — 12 hand-written E1 candidates (polygon flat
  points, point-list form, explicit close, multi-list form, 200/400-vertex
  cliffs, batched sinusoid, power-basis cubic, list-batched point-list Bézier,
  parametric line, point cloud, polygon inequality); `run_e1()` screenshots
  each and records ink fraction; `e2_agreement()` matches rows by
  image+config and computes Pearson r with `n >= 30 && r >= 0.95` gate.
- `cli.py` — added `render`, `eval`, `sweep`, `report`, and `exp e1|e2`.
- `pipeline.py` — `dcomp run` now also writes `render-self.png` and records a
  `render` timing.
- `assemble.py` — changed `view_bounds` from 5%-padded to exact image extent so
  a Desmos screenshot at reference size matches `00-pre.png` pixel-for-pixel;
  updated `test_assemble.py`.
- `pyproject.toml` — import-linter layers updated so `evaluate` sits above
  `pipeline` and `render` (sweep/report depend on them); `lint-imports` KEPT.
- Tests added: `test_metrics.py`, `test_render.py`, `test_sweep_report.py`,
  `test_experiments.py` (metrics edge cases, IR self-render coverage, Desmos
  key/playwright error paths, multi-process sweep + resume + error rows +
  report files, CLI sweep/report/render/eval, E1 candidates + E2 gate).

**Commands run.**
```bash
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pytest
.venv/bin/lint-imports
.venv/bin/dcomp sweep assets/samples/portrait.png \
  --colors 6,10,14 --epsilon 0.5,1,2 --vertices 24,48 --tier polygon \
  --renderer self --workers 4 --out results/m2-self-portrait.jsonl \
  --out-dir out/sweep-m2
.venv/bin/dcomp report results/m2-self-portrait.jsonl -o report
```

**Results.**
- `pytest`: 71 passed. `ruff check` / `ruff format`: clean.
  `lint-imports`: Layered architecture KEPT (41 files, 81 dependencies).
- Local self-render sweep: 18/18 cells ok in 23.5 s wall with 4 workers on
  `portrait.png` (k ∈ {6,10,14}, ε ∈ {0.5,1,2}, V ∈ {24,48}, tier P).
  Self-render SSIM medians ranged 0.4219 (k=6, ε=0.5, V=24) to 0.4673
  (k=14, ε=1.0, V=48); best row also had MS-SSIM 0.6826, boundary IoU 0.4932,
  mean ΔE 6.08, seam ΔE 12.85, self-render frame 276 ms.
- Report generated at `report/index.html` with `figures/pareto.png`, per-image
  and qualitative figures, `metrics.json`, `table-configs.md`, `methods.md`.
- Two spec bugs caught while testing: `ssim()` delegated shape mismatch to
  skimage with a different message (added explicit check); viewer placeholder
  `__API_KEY__` was unexpectedly rewritten to a hex string at one point during
  the session and restored/verified (`grep` shows `__API_KEY__`).

**Limitations / pending.**
- **M2 gate not yet met:** no live Desmos renders, no E1 answers, no E2
  agreement coefficient, because `DESMOS_API_KEY` is absent and `playwright` is
  not installed. Next step when key is available:
  `pip install -e '.[api]' && playwright install chromium`, then
  `dcomp exp e1`, a 30+ cell `--renderer desmos` sweep, `dcomp exp e2`,
  and regenerate the report using real Desmos rows.
- `desmos_api.py` uses Playwright `page.set_content(html)` rather than an HTTP
  localhost server; functionally equivalent for a self-contained viewer but not
  yet live-verified.
- `pan_latency_ms` is currently recorded as `null`; frame_ms is measured for
  self-render and screenshot time for Desmos. Pan-latency probing is deferred
  (E6/M3).
- Report bootstrap CI is over images; with one sweep image the interval is a
  point. Config ranking is not decided from this local sweep ("no tuning before
  M2" and self-render numbers are not reportable ground truth).
- No baseline flat-fill (no-outline) artifact yet; tier PL/C and tuning remain
  M3.
