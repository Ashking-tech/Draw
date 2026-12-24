# 14 — M2 live Desmos results

Live validation was run on 2026-12-24 with a real `DESMOS_API_KEY`, system
Chrome (`/usr/bin/google-chrome`), Playwright 1.66.1, and `.venv` Python 3.14.

## E1 — What one expression can plot

Twelve hand-written candidates were rendered through the real Desmos API; all
12 screenshots were produced in `out/e1/` (machine-readable ink fractions in
`out/e1/results.json`). Findings:

- A single ring works as `polygon([p1, p2, ...])` or as a list of point lists;
  the closing edge is implicit (specifying the first point again does not change
  the result).
- 200- and 400-vertex polygons render in one expression.
- A batched `function` sinusoid such as `y = sin(x) + [0, 1, 2]` draws the
  expected family of curves.
- `polygon([ring1], [ring2])` is **not** a multi-ring primitive: Desmos draws
  connecting line segments between the lists. Tier P therefore emits
  **one closed `polygon(...)` expression per outer ring**, in layer paint order.
- Holes are repeatedly handled by painting over in layer order (`fillOpacity`
  is preserved); the batched list-Bézier candidate did not produce the intended
  curves and is not used by tier P.

## E2 — Self-render agreement

30 matched cells on `assets/samples/graphic.png` were rendered with both the
self renderer and the real Desmos screenshot renderer:

- Grid: `colors ∈ {4, 6, 8, 10, 12}`, `epsilon ∈ {0.5, 1, 2}`,
  `vertices_per_region ∈ {24, 48}`, tier `polygon`, fixed seed.
- Real Desmos sweep: 30/30 rows `ok` in `results/m2-desmos-graphic.jsonl`.
- Self-render sweep (after the per-ring compositing fix):
  30/30 rows `ok` in `results/m2-self-graphic-v2.jsonl`.
- Matched agreement (`results/m2-e2.json`):
  **Pearson r = 0.99247** over 30 matched configs, threshold 0.95,
  `passed = true`, decision **self-render allowed as a proxy**.
- Real Desmos screenshots remain the ground truth; self-render is used only for
  cheap offline sweeps after this gate.

The real-Desmos Pareto report is generated with:

```bash
dcomp report results/m2-desmos-graphic.jsonl -o report --e2 results/m2-e2.json
```

## Limitations

- The test key is a Desmos **trial key**. Its API inserts a visible
  “Desmos Trial Key” overlay at the bottom-center of screenshots. The watermark
  is not tampered with or hidden; it slightly perturbs SSIM and is documented as
  a key limitation. A paid/production key removes it; the pipeline and metric
  code are unchanged.
- The M2 gate demonstrates one image with a 30-cell grid. Multi-image sweeps and
  tuning belong to M3; no defaults were tuned from this single-image grid.
- `pan_latency_ms` remains deferred to E6/M3.
- `results/`, `out/`, and `report/` are local gitignored artifacts; rerun the
  commands above to reproduce them (the API key is required only for Desmos
  screenshots and E1).
