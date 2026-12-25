# 08 — Roadmap

Estimates are for one focused developer. They assume the spec is settled
(it is) and that nothing exotic breaks (DiffVG will).

---

## M0 — Groundwork (0.5 day)

- [x] Repo skeleton per [11](11-repo-layout.md), `pyproject.toml`, pre-commit,
      ruff, pytest wired.
- [x] `ir/` models + JSON schema + `dcomp validate`.
- [x] Sample corpus: 10 images at `max_side=640`, chosen to span categories:
      portrait, logo/mark, landscape, line art, busy texture, low contrast,
      high-contrast graphic, text-heavy, near-monochrome, wide aspect.
      **Pre-register this list** — no adding flattering images later.
- [x] Desmos API key obtained; `viewer.example.html` renders a hardcoded
      expression.

**Gate:** `dcomp validate` round-trips a hand-written IR file; viewer shows a
triangle.

---

## M1 — End-to-end spike (2 days)

The goal is a graph that a human recognizes. Nothing is tuned.

- [x] `preprocess` (resize + white composite).
- [x] `quantize` (Lab k-means, k=12, no smoothing yet).
- [x] `trace` backend A (Potrace subprocess + minimal SVG path parser).
- [x] `fit` — passthrough for tier P (arc-length resample + Douglas–Peucker).
- [x] `assemble` → IR.
- [x] `emit` tier P only: `graph.txt` + `viewer.html`.
- [x] `cli run` wiring with stage artifacts.

**Gate (S1, S2):** `dcomp run assets/samples/portrait.jpg` produces a viewer
that unmistakably shows the portrait. No manual editing. Under 60 s.

> Day-1 target: quantize + Potrace + polygon emit + viewer. Day-2 target:
> assemble/CLI/artifact plumbing and the first honest look at the output.

---

## M2 — Measurement (3 days)

Nothing gets tuned before this exists.

- [x] `render/selfrender.py` — Cairo or `cv2.fillPoly` over the IR.
- [x] `render/desmos_api.py` — Playwright: load self-contained viewer HTML,
      wait for render-complete, `screenshot({width,height})` at reference
      resolution. Live-verified with a real key; trial-key watermark noted.
- [x] `evaluate/metrics.py` — SSIM, MS-SSIM, boundary IoU, mean ΔE, seam ΔE.
- [x] `evaluate/sweep.py` — resumable JSONL, process pool, cell hashing.
- [x] `report/` generator — Pareto figure + config table.
- [x] **E1** (what one expression can plot) and **E2** (renderer agreement).
      Live results: 12/12 E1 candidates rendered; 30 matched Desmos/self cells
      give Pearson `r = 0.99247` (threshold 0.95), so self-render is allowed as
      a proxy. Details: [14](14-m2-live-results.md).

**Gate (S3):** a Pareto plot from real Desmos renders for one image, with a
stated self-render agreement coefficient. E1 answered in writing.
Status: **met** — `report/` from `results/m2-desmos-graphic.jsonl`, E2
`r = 0.99247`, E1 writeup in [14](14-m2-live-results.md).

---

## M3 — Tuning and tiers (2 days)

- [x] Tier PL and tier C emitters (power-basis cubics).
- [x] Segment-merge pass in `fit` for backend A.
- [x] **E3, E4, E5, E6, E7** sweeps (E7 run in lighter 8-image form; see [15](15-m3-tuning-results.md)).
- [x] Tier-selection heuristic from E7.
- [x] Seam bleed + `fillOpacity` defaults from E5.
- [x] Hard caps in config from E6.

**Gate (S4):** full corpus Pareto figure with three tiers; defaults are
justified by named experiments, not vibes; graph is still interactive.
Status: **met** — `results/m3/report/index.html`, E7-lite limitation and all
decision tables in [15](15-m3-tuning-results.md).

---

## M4 — DiffVG refinement (4–6 days, high variance)

- [ ] Contained environment for `pydiffvg` (or the pure-PyTorch fallback —
      decide within the first day, do not sink 3 days into a build).
- [ ] Shared-vertex parameterization (the joint-constraint detail).
- [ ] Loss with segment-pruning term.
- [ ] Self-intersection reject/revert.
- [ ] Per-region mode for CPU.
- [ ] **E8** partial: baseline vs refined.

**Gate:** either the acceptance thresholds in [07](07-ml-refinement.md) are met,
or the negative result is written up and the stage is disabled by default.

---

## M5 — Saliency budget (2–3 days)

- [ ] Edge-density and contrast saliency (free signals first).
- [ ] Face detection for portraits.
- [ ] Error-greedy reallocation (the actual algorithm).
- [ ] **E8** complete.

**Gate:** ≥ +0.005 SSIM at equal budget, or documented negative result.

---

## M6 — Polish (2 days)

- [ ] `report/index.html` writeup with all figures code-generated.
- [ ] Qualitative small multiples.
- [ ] README quickstart that works from a clean clone.
- [ ] CI: lint, unit tests, one end-to-end run on a tiny image.
- [ ] Reproduction script: one command, fixed seeds, produces the report.

**Gate (S5, S6):** `make reproduce` from clean checkout regenerates every
number in the writeup.

---

## Timeline summary

| Phase | Days | Cumulative | Risk |
|---|---|---|---|
| M0 | 0.5 | 0.5 | low |
| M1 | 2 | 2.5 | low |
| M2 | 3 | 5.5 | medium (Playwright/API flakiness) |
| M3 | 2 | 7.5 | low |
| M4 | 4–6 | 11.5–13.5 | **high** (DiffVG build) |
| M5 | 2–3 | 13.5–16.5 | medium |
| M6 | 2 | 15.5–18.5 | low |

The demo is real at day 2.5. The **results section** is real at day 7.5.
Everything after that is the science, and the science is optional in the sense
that a clean negative result is an acceptable outcome.

---

## Sequencing rules

1. **No tuning before M2.** Hand-tuning ε against your eyes produces a number
   you can't defend and a week you can't get back.
2. **E1 before any batched emitter.** The batched design is the most
   architecturally invasive thing in the project and it rests on one unverified
   platform behaviour.
3. **Tier P ships first and never breaks.** It's the fallback when everything
   else fails, and it's the honest baseline for the ablation table.
4. **DiffVG is timeboxed to one day of build attempts.** Then switch to the
   pure-PyTorch polygon rasterizer or coordinate descent.
5. **Every default in `config.py` cites the experiment that set it.** If it
   can't cite one, it's a TODO, not a default.

---

## Explicitly deferred (post-v1, do not start)

- Gradients via polygon bands.
- Holes via keyhole cutter (paint-over ships instead).
- Text/typography handling.
- Go port of fit/emit.
- Web UI beyond the single viewer page.
- Interactive sliders (color count / ε as Desmos sliders — cute, not research).
