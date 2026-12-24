# 2026-12-24 — M2 live Desmos validation

**Objective.** Complete the live M2 gate using a real `DESMOS_API_KEY`: run E1,
run matched real-Desmos and self-render sweeps, run E2, regenerate the report
from real Desmos rows, and record findings.

**Environment.**
- Linux, working dir `/home/ashking/Projects/draw`
- `.venv` Python 3.14; `playwright` 1.66.1; system Chrome
  `/usr/bin/google-chrome`; `DESMOS_API_KEY` loaded from gitignored `.env`
- Do not print or commit `.env` contents.

**Fixes made during live validation.**
- `emit/tier_p.py`: emit one closed `polygon(...)` expression per outer ring.
  Live E1 showed `polygon([ring1],[ring2])` is not a multi-ring primitive and
  draws connecting segments; holes remain paint-over in layer order.
- `emit/viewer.py`: screenshot mode hides calculator chrome via
  `render_viewer_html(..., screenshot=True)`.
- `render/desmos_api.py`: wait 750 ms after `__RENDER_DONE__` because Desmos
  draws expressions asynchronously after `setExpressions`.
- `render/selfrender.py`: rasterize/paint each outer ring separately to match
  the emitter and avoid overlapping-ring mask bug (E2 r improved from ~0.837 to
  0.9925).
- `evaluate/report.py` + `cli.py`: report accepts `--e2 PATH` and includes the
  E2 agreement line in methods/HTML.
- Tests updated for per-ring polygon emission.

**Commands run.**
```bash
.venv/bin/dcomp exp e1 -o out/e1
.venv/bin/dcomp sweep assets/samples/graphic.png \
  --colors 4,6,8,10,12 --epsilon 0.5,1,2 --vertices 24,48 \
  --renderer desmos --workers 2 --out results/m2-desmos-graphic.jsonl
.venv/bin/dcomp sweep assets/samples/graphic.png \
  --colors 4,6,8,10,12 --epsilon 0.5,1,2 --vertices 24,48 \
  --renderer self --workers 4 --out results/m2-self-graphic-v2.jsonl
.venv/bin/dcomp exp e2 --self results/m2-self-graphic-v2.jsonl \
  --desmos results/m2-desmos-graphic.jsonl -o results/m2-e2.json
.venv/bin/dcomp report results/m2-desmos-graphic.jsonl -o report \
  --e2 results/m2-e2.json
```

**Results.**
- E1: 12/12 candidates screenshotted in `out/e1/`. Single-ring polygon works
  with flat points or point lists, closing vertex implicit; 200/400-vertex
  polygons render; batched `function` sinusoid works; multi-list polygon is not
  multi-ring; batched list-Bézier candidate did not produce curves.
- Real Desmos sweep: 30/30 ok. Self sweep: 30/30 ok.
- E2: 30 matched configs, Pearson `r = 0.99247` (threshold 0.95),
  `passed=true`, decision “self-render allowed”.
- `report/` regenerated from real Desmos rows with E2 note in `methods.md` and
  `index.html`.

**Limitations.**
- Trial key produces a visible bottom-center “Desmos Trial Key” watermark on
  screenshots; left untouched and documented as a limitation affecting metrics
  slightly. Use a paid key for watermark-free captures.
- Single-image gate (graphic.png) with 30 cells; multi-image tuning deferred to
  M3.
- `results/`, `out/`, `report/` are gitignored local artifacts.
