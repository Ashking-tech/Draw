# Desmos Compiler (`dcomp`)

Turn a raster image into a **Desmos graph**: flat color layers, fitted Bézier
outlines, and a fidelity-vs-equation-count curve that proves the thing works.

Status: **M2 live gate passed** — tier P emits one `polygon(...)` per outer
ring, 30 real Desmos / self-render pairs agree at Pearson `r = 0.99247`
(E2 allowed self-render as an offline proxy), and E1 is answered in
[`docs/14-m2-live-results.md`](docs/14-m2-live-results.md). `dcomp run IMAGE -o
out/` runs preprocess → quantize → trace → fit → assemble → emit (tier P) →
self-render and writes `00-pre.png` … `04-graph.json`, `graph.txt`,
`viewer.html`, and `render-self.png`.

Measurement commands (M2):

```bash
# local visual inspector for runs/artifacts (open the printed URL)
dcomp ui -o out --port 8765

# fast proxy render of an IR document
dcomp render out/04-graph.json --renderer self -o out/render-self.png

# metrics against the preprocessed reference
dcomp eval out/render-self.png --reference out/00-pre.png

# resumable sweep (self renderer works offline; desmos needs DESMOS_API_KEY
# plus `pip install -e '.[api]'` and `playwright install chromium`)
dcomp sweep assets/samples/portrait.png \
  --colors 6,10,14 --epsilon 0.5,1,2 --vertices 24,48 \
  --renderer self --workers 4 --out results/sweep.jsonl

# Pareto figures + tables + metrics.json + index.html
dcomp report results/sweep.jsonl -o report/

# real-Desmos M2 report with the E2 agreement note
dcomp report results/m2-desmos-graphic.jsonl -o report --e2 results/m2-e2.json

# E1 (12 candidate expressions) and E2 (renderer agreement gate)
dcomp exp e1 -o out/e1
dcomp exp e2 --self results/self.jsonl --desmos results/desmos.jsonl \
  -o results/e2.json
```

Desmos API key setup:

```bash
cp .env.example .env
# edit .env and set DESMOS_API_KEY=your-key
```

`dcomp` automatically loads `.env` from the current directory (or repo root).
Existing shell environment variables and `--api-key` take precedence. `.env`
is gitignored — never commit it.

See [`docs/14-m2-live-results.md`](docs/14-m2-live-results.md) for E1 findings,
the 30-cell E2 agreement result, and the trial-key watermark limitation;
`logs/2026-12-24-m2-measurement.md` records the earlier offline harness run.
Until E2 passed, no self-render number was reported as a Desmos result; the
E2 gate remains documented in `docs/06-evaluation.md`.

---

## Studio UI (`dcomp ui`)

`dcomp ui` serves a dependency-free local dashboard (stdlib HTTP server + plain
HTML/CSS/JS, no build step, binds `127.0.0.1` by default) for inspecting any
run under `out/`:

```bash
.venv/bin/dcomp ui -o out --port 8765
# open http://127.0.0.1:8765/
```

- Sidebar lists every discovered run (searchable, newest first) with a
  thumbnail and self/Desmos badges.
- **Image progression** shows reference, quantized labels, self render, and
  real Desmos screenshot side by side, plus any future image artifacts as they
  appear. Images auto-refresh every 1.5 s while a run is selected.
- **Metrics** are computed on demand from `00-pre.png` against
  `render-self.png` / `render-desmos.png`.
- **All artifacts** is discovered dynamically from the run directory: images
  render inline, JSON/text files get Preview/Raw links, so new pipeline stages
  show up without UI changes. (`viewer.html` is intentionally never served
  because it can contain an API key.)
- **Budget & source**, **Config & timings**, **Layers**, and **Warnings** are
  read from `04-graph.json`.
- **New run** builds the config form dynamically from the `RunConfig` dataclass
  and starts the pipeline in a background thread; artifacts stream into the
  view as each stage writes them. Optional live Desmos screenshot capture uses
  `DESMOS_API_KEY` from `.env`.

---

## One-paragraph pitch

A photo goes in. Out comes a Desmos graph — a set of expressions you can paste
into desmos.com or load through the API — that reconstructs the image as flat
color regions bounded by smooth curves. The interesting artifact is not the
graph, it's the **Pareto curve**: how much image fidelity (SSIM) you buy per
expression, and whether learned refinement moves that curve outward compared to
the classical baseline.

---

## The three corrections to the naive pipeline

The pipeline in the original sketch is 80% right. Three things need fixing
before they become expensive:

1. **Potrace already does Bézier fitting.** Its SVG backend performs corner
   detection, optimal polygon approximation, and least-squares cubic fitting
   (`alphamax`, `opttolerance`). Bolting Schneider's `FitCurve` on top of
   Potrace output is fitting curves to curves. → [ADR-001](docs/10-decisions.md#adr-001-potrace-vs-schneider)

2. **"One expression per list" is promising but unproven — and expression count
   isn't the only cost.** Desmos broadcasts lists in function expressions
   (`y=\sin(x)+[0,1,2]` draws three curves). The same is *plausible* for
   parametric curves if all control points live in equal-length lists — which
   would collapse every Bézier into one expression — but it is not documented.
   That is experiment **E1**, not a design assumption. And even a batched
   expression still evaluates N curves, so *performance* scales with drawn
   geometry no matter what the expression counter says. The architecture
   therefore treats cost as **three-dimensional** — expressions, total
   vertices/evaluations, fidelity — and keeps a guaranteed-simple tier (one
   filled `polygon` per layer) underneath the batched ones.
   → [ADR-003](docs/10-decisions.md#adr-003-three-dimensional-cost-model)

3. **Self-rasterization is not a measurement.** If your harness rasterizes
   your own IR, your SSIM describes your renderer, not Desmos. The harness has
   to eventually screenshot the real Desmos canvas via Playwright.
   → [ADR-004](docs/10-decisions.md#adr-004-evaluate-the-real-renderer)

A fourth, smaller one: a Desmos `polygon` can be **both** the outline and the
fill of a region (stroke + `fillOpacity`). One expression, two jobs. That is
the cheapest possible representation of a flat region and it should be the
default tier, not the fallback.

---

## Documentation index

| Doc | Contents |
|---|---|
| [00-overview.md](docs/00-overview.md) | Problem, scope, success criteria, non-goals |
| [01-architecture.md](docs/01-architecture.md) | System diagram, module boundaries, data flow |
| [02-pipeline.md](docs/02-pipeline.md) | Stage-by-stage spec: inputs, outputs, params, failure modes |
| [03-desmos-constraints.md](docs/03-desmos-constraints.md) | Platform model: expressions, lists, polygons, API, colors |
| [04-ir-and-contracts.md](docs/04-ir-and-contracts.md) | The intermediate representation + JSON schema |
| [05-emitters.md](docs/05-emitters.md) | LaTeX emitters, tiers, budget math, HTML viewer |
| [06-evaluation.md](docs/06-evaluation.md) | Harness, metrics, sweep protocol, experiment backlog |
| [07-ml-refinement.md](docs/07-ml-refinement.md) | DiffVG refinement, saliency budget, the bar to clear |
| [08-roadmap.md](docs/08-roadmap.md) | Phases M0–M6, acceptance criteria, time estimates |
| [09-risks.md](docs/09-risks.md) | Risk register |
| [10-decisions.md](docs/10-decisions.md) | ADR log |
| [11-repo-layout.md](docs/11-repo-layout.md) | File tree, modules, CLI surface, dependencies |
| [12-glossary.md](docs/12-glossary.md) | Terms |
| [13-concepts-and-why.md](docs/13-concepts-and-why.md) | **Learning doc** — every technique we use, why it earns its place, and what we rejected |
| [14-m2-live-results.md](docs/14-m2-live-results.md) | E1 findings, E2 agreement (`r=0.99247`), live Desmos report usage, watermark caveat |

---

## Reading order

- **Want the plan?** [08-roadmap.md](docs/08-roadmap.md)
- **Want to build?** [01-architecture.md](docs/01-architecture.md) → [02-pipeline.md](docs/02-pipeline.md) → [11-repo-layout.md](docs/11-repo-layout.md)
- **Want the results section?** [06-evaluation.md](docs/06-evaluation.md)
- **Want to know what will break?** [09-risks.md](docs/09-risks.md) and [03-desmos-constraints.md](docs/03-desmos-constraints.md)
- **Want to understand the maths?** [13-concepts-and-why.md](docs/13-concepts-and-why.md) — start here if you're learning rather than shipping

---

## Headline milestones

| Milestone | Deliverable | Gate |
|---|---|---|
| M0 | Spec + sample corpus | Docs merged, 10 test images |
| M1 | `dcomp run` end-to-end | PNG → `.txt` + `viewer.html`, graph visibly resembles input |
| M2 | Evaluation harness | SSIM vs expression-count plot from **real Desmos renders** |
| M3 | Tuning + tiers | Tier sweep, best config picked per image class |
| M4 | DiffVG refinement | Beats M3 baseline on the Pareto curve, or is cut |
| M5 | Saliency budget | Non-uniform ε beats uniform ε at equal expression count |
| M6 | Polish | Reproducible demo, docs, writeup |
