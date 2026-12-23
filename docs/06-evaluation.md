# 06 — Evaluation

This is the results section. It is the reason the project is worth doing, and
it is the part most likely to be quietly wrong. Treat it as a product, not a
script.

---

## Principle: measure the artifact you ship

A harness that rasterizes our own IR measures **our renderer**, not Desmos.
That's a useful fast proxy and a terrible ground truth. So: two renderers,
used for different jobs.

| Renderer | How | Speed | Role |
|---|---|---|---|
| **self-render** | Cairo/Skia or `cv2.fillPoly` over the IR | ~50 ms | inner loop, sweeps, CI |
| **desmos-render** | Playwright → desmos.com API → `screenshot()` | ~2–5 s | ground truth, every reported number |

**Gate (E2):** self-render SSIM must correlate with desmos-render SSIM at
r ≥ 0.95 across ≥ 30 configurations. If it doesn't, self-render is banned from
the report and only used for smoke tests. No exceptions, no "it's close enough."

---

## Reference image

Compare against `out/00-pre.png` (the preprocessed image), **not** the original.
Otherwise every result is punished for the resize, and the resize is a
deliberate, reported choice. Keep the original alongside for the visual figure.

Also keep a `baseline/` reference: a flat-fill, no-outline reconstruction
(layers only, no curves) so "the curves are doing something" is measurable
rather than assumed.

---

## Metrics

### Primary

- **SSIM** (structural similarity, `skimage.metrics.structural_similarity`,
  Gaussian window, 11×11, `data_range=255`) — the headline number.
- **Expression count** — the x-axis.
- **Total vertices / curve evaluations** — the hidden cost axis.

### Secondary

- **MS-SSIM** — better matches human judgement at multiple scales; report it
  because single-scale SSIM over-rewards flat regions, which is exactly our
  failure mode.
- **Mean ΔE (CIEDE2000) over flat interiors** — color fidelity, decoupled from
  geometry. Catches "right shapes, wrong colors."
- **Boundary IoU** — dilate both edge maps by 2px and compute IoU. This is the
  metric that actually reflects "does the outline land in the right place";
  SSIM barely notices a 1px offset.
- **Seam visibility** — mean |ΔE| along shared boundaries; measures the
  antialiasing hairline problem from [03](03-desmos-constraints.md) §3.
- **Render time / frame latency** — wall-clock for `screenshot()`, plus a
  pan-latency probe (drag the canvas 20 frames, take the median frame delta).
  This is the interactivity axis that expression count alone does not capture.

### Deliberately not primary

LPIPS — it needs a network download, it's slow, and on flat-color
reconstructions it mostly tracks SSIM. Report once at M3 as a sanity check,
then drop it.

---

## The Pareto surface, not the Pareto curve

Two axes is a lie here. The cost has two components, so the honest object is a
**surface**: SSIM over (expressions, vertices). Practical presentation:

1. **Main figure** — SSIM vs expressions, with vertex count encoded as marker
   size (or three separate lines for vertex caps 24 / 48 / 96). Caption states
   the third axis explicitly.
2. **Scalarized cost** for ranking configs:

   ```
   cost = α·expressions + β·(vertices/100) + γ·(frame_ms/16)
   score = SSIM − λ·cost
   ```

   with `α=1, β=1, γ=1, λ=0.002` as defaults, swept in E6. Any ranking is
   explicitly conditional on these weights — say so in the caption.
3. **Per-image small multiples** — 4–6 representative images (portrait, logo,
   landscape, line art, busy texture, low-contrast) so the corpus median can't
   hide a category failure.

---

## Sweep harness

```
dcomp sweep \
  --images assets/samples/*.png \
  --colors 6,10,14 \
  --epsilon 0.5,1,2,4 \
  --tier polygon,pl,curve \
  --vertices 24,48,96 \
  --renderer desmos \
  --out results/sweep-01.jsonl
```

- Each cell is independent → `ProcessPoolExecutor`, `workers = min(cpu, 8)`.
  Playwright instances are the bottleneck; cap at 4 concurrent browsers.
- **Resumable**: append-only JSONL, keyed by cell hash. Re-running skips
  completed cells. This is mandatory — a 3-way sweep with 6 images is 648 cells
  and it *will* get interrupted.
- Every row records the full config, the artifact paths, all metrics, and the
  code version. A row is reproducible from itself.
- Aggregation is a separate step (`dcomp report results/sweep-01.jsonl`) so
  you can re-plot without re-running.

### Row schema

```jsonc
{
  "cell": "a3f19c…",
  "image": "portrait.jpg",
  "config": {"colors":12,"epsilon":1.0,"tier":"polygon","vertices":48,"seed":0},
  "artifacts": {"graph":"out/…/04-graph.json","desmos":"out/…/render-desmos.png"},
  "metrics": {"ssim":0.781,"ms_ssim":0.802,"boundary_iou":0.63,"delta_e_mean":4.1,
              "seam_delta_e":1.9,"frame_ms":14.2,"pan_latency_ms":41},
  "budget": {"expressions":12,"vertices":4212,"curves":0,"fills":12},
  "code_version": "0.3.1",
  "duration_s": 6.4
}
```

---

## Statistical honesty

- Corpus aggregation: **median + IQR**, never mean (SSIM distributions are
  left-skewed; a single blown-up image drags the mean).
- Report **bootstrap 95% CIs** over images (n=1000 resamples) on the headline
  comparison. If the CI on "refined beats baseline" crosses zero, the answer is
  "no".
- Report **n** and the sample list. Six images is a demo, not a result; target
  30+ for anything claimed in a writeup.
- Fix seeds everywhere. Same input + same config must produce byte-identical
  IR (S5).

## Threats to validity (write these into the report)

| Threat | Mitigation |
|---|---|
| Screenshot resolution ≠ reference resolution | Force `screenshot({width, height})` to match `00-pre.png` exactly; assert it |
| Desmos background is white, our reference may not be | Composite reference over white in preprocess; assert corner pixel is white |
| SSIM rewards blank areas | Report boundary IoU alongside; include the no-curve baseline |
| Resolution confound (more pixels = higher SSIM) | All images at the same `max_side`; report the resize factor |
| Self-render optimism | E2 gate; desmos-render for every reported number |
| Cherry-picked images | Pre-register the sample list at M0; report all of it |
| Expression count measured before batching | Count from `getState()`, not from our emitter's estimate |

---

## Experiment backlog

Run in order. Each has a decision attached — that's what makes it an
experiment and not a benchmark.

### E1 — What can one expression plot? *(blocks the emitter design)*
Method: hand-write 12 candidate expressions in the API, screenshot each.
Answer: does list-batched parametric Bézier work; does `polygon` accept a
point list; is the closing vertex implicit; where is the vertex-count cliff.
**Decision:** batched emitter (yes/no); default vertex cap.

### E2 — Self-render vs Desmos render agreement
Method: 30 configs, both renderers, correlate SSIM.
**Decision:** is self-render allowed in reported numbers? (r ≥ 0.95 or banned)

### E3 — SSIM vs color count
Method: k ∈ {2,4,6,8,10,12,14,16,20,24}, ε fixed, tier P.
**Decision:** default k per image class; where diminishing returns start.

### E4 — Segment count vs ε
Method: ε ∈ {0.3,0.5,1,2,4,8}, tier C.
**Decision:** default ε; confirm `segments ∝ 1/√ε`.

### E5 — Fill opacity and seam bleed
Method: `fillOpacity` ∈ {0.7,0.85,0.9,1.0} × bleed ∈ {0, 0.25px, 0.5px}.
**Decision:** defaults for `fillOpacity` and bleed.

### E6 — Performance cliff
Method: ramp expressions 50→2000 and vertices 24→400 at fixed content; measure
frame time and pan latency.
**Decision:** the hard caps in config; the ceiling in the budget heuristic.

### E7 — Tier crossover
Method: for each image, all three tiers at matched SSIM; compare expressions.
**Decision:** the tier-selection heuristic in [05](05-emitters.md).

### E8 — ML ablation
Method: baseline (Potrace+Schneider, tuned) vs +DiffVG vs +saliency budget vs
both, on the full corpus, same expression budget.
**Decision:** ship the ML stages or document them as negative results.

---

## Report format

`dcomp report` writes `report/`:

```
report/
  index.html          # the writeup skeleton, figures embedded
  figures/
    pareto.png        # main figure
    per-image/*.png   # small multiples
    qualitative/*.png # source | self-render | desmos-render side by side
  table-configs.md
  table-ablation.md
  metrics.json        # machine-readable, everything
  methods.md          # auto-filled from config + code version
```

Every figure is generated by code from `results/*.jsonl`. No hand-edited
numbers, ever — that's how results sections rot.

## Qualitative figure protocol

For each sample: `source | tier P | tier PL | tier C | desmos render`, at
matched size, with expression count under each. Reviewers trust the picture
more than the plot; make the picture honest by using the same image order and
scale everywhere.
