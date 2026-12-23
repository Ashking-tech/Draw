# 00 — Overview

## The problem

Desmos is a graphing calculator, not a drawing tool. Every mark on a Desmos
canvas must be expressed as an equation. Reconstructing a raster image inside
Desmos is therefore a **vectorization problem under a hostile cost model**:
expressions are expensive, vertices are expensive, and the platform is
undocumented about where the limits actually are.

We are not the first to do this (people have hand-traced portraits in Desmos
for years). We are trying to do it **automatically, measurably, and with an
honest Pareto curve**.

## What we are building

```
image.png ──► [ dcomp ] ──► graph.txt      (plain LaTeX, paste-able)
                        ├─► graph.json     (IR, machine-readable)
                        ├─► viewer.html    (Desmos API, needs a key)
                        └─► report/        (SSIM, counts, plots)
```

Plus a sweep harness that answers: *for this image, what is the best fidelity
achievable at 50 expressions? at 200? at 1000?*

## Scope

**In scope**

- Flat-color vectorization: quantize → trace → fit → emit.
- Both output tiers (polygon-per-layer, curve-per-Bézier) behind one interface.
- A real measurement loop against the Desmos renderer.
- Optional learned refinement (DiffVG) and saliency-weighted error budgets.

**Out of scope (v1)**

- Photorealistic gradients. Flat fills only. Desmos can fake gradients with
  many thin polygons; that multiplies expression count and is a v2 problem.
- Text and typography reconstruction.
- Animation / sliders / interactive graphs.
- Desmos 3D and Desmos Geometry.
- Client-side (WASM) execution. Python only for v1.

## Success criteria

| # | Criterion | Threshold |
|---|---|---|
| S1 | End-to-end run on a 512×512 image | < 60 s on CPU, no manual steps |
| S2 | Visual resemblance | A human says "that's the picture" at ≤ 300 expressions |
| S3 | Objective fidelity | SSIM ≥ 0.75 at ≤ 300 expressions on the sample corpus median |
| S4 | Interactivity | Graph remains draggable/smooth in the browser (< 100 ms pan latency) |
| S5 | Reproducibility | Same input + same seed → byte-identical `.txt` |
| S6 | Honest ML claim | Refinement either improves the Pareto curve or is documented as a negative result |

S2 and S4 are deliberately subjective/empirical because the platform limits are
not published. See [03-desmos-constraints.md](03-desmos-constraints.md) and
experiments E1–E3 in [06-evaluation.md](06-evaluation.md).

## What "done" looks like for the writeup

One figure: SSIM (y) vs expression count (x), three lines — polygon tier,
curve tier, refined — across the sample corpus, with shaded interquartile
bands. One table: per-image best config. One paragraph: where it fails and why.

## Design philosophy

1. **The baseline must be strong before anything learned is added.** Potrace +
   good quantization is a genuinely good vectorizer. ML has to beat it, not
   decorate it.
2. **Measure the artifact you ship.** Not a proxy for it.
3. **Every knob gets a sweep.** ε, color count, tier, vertex budget — none of
   them get hand-tuned constants in the final report.
4. **Degrade gracefully.** If the API key is missing, if Potrace is absent, if
   CUDA is unavailable — the pipeline still produces something.
