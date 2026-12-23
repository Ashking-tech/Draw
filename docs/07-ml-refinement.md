# 07 — ML refinement (M4–M5)

Two learned components. Both are optional, both must beat a tuned classical
baseline on the same metric, or they get documented as negative results and
cut.

**The baseline is not a strawman.** Potrace's curve optimizer plus a well-tuned
k-means is a genuinely good vectorizer. It has been the state of the art for
tracing since 2003 and it is what every "convert image to SVG" tool ships.
Assume it is strong. If the learned stage only wins at badly-tuned settings,
it has won nothing.

---

## M4 — Differentiable refinement (DiffVG)

### Idea

Take the fitted IR as **initialization**. Treat control points (and optionally
layer colors and per-segment opacity) as free parameters. Render
differentiably, minimize perceptual loss against the target, backprop. The
gradient knows things the greedy fitter doesn't: which control point, moved
1 px, buys the most error reduction *globally*.

Expected win: same SSIM at fewer segments (or higher SSIM at the same count).
Reported in the literature as 10–30% segment reduction; we should expect the
low end because Potrace is a strong init.

### Setup

- **Rasterizer**: DiffVG (`pydiffvg`). It's the only mature option.
- **Loss**: `L = 1 − SSIM + λ·LPIPS` with λ ≈ 0.1, plus a **segment-count
  penalty** so the optimizer can *prune* (a segment whose opacity/area → 0 gets
  removed and re-fitted). Without the pruning term you get the same count at
  higher SSIM, which is a weaker claim.
- **Optimizer**: Adam, lr 1.0 on coordinates (they're in pixels, so this is a
  reasonable step), lr 0.01 on colors, 300–800 iterations, cosine decay.
- **Constraints**: keep joints shared (optimize the vertex pool, not segment
  endpoints independently) or the curve falls apart at every joint. This is the
  single most important implementation detail.
- **Regularization**: small L2 toward the init to prevent drift into
  degenerate self-intersecting shapes; reject-and-revert on self-intersection.

### Honest risk: DiffVG is old

`pydiffvg` targets PyTorch ~1.x with a hand-written CUDA/C++ extension. It
breaks on modern toolchains, needs a specific CUDA version, and CPU-only builds
are slow (minutes per image). This is a real project risk, not a footnote.

Mitigations, in order of preference:

1. **Isolate it.** `refine/` is an optional extra (`pip install .[refine]`),
   never imported by the base pipeline. CI runs without it.
2. **Contained environment**: a dedicated venv/conda env or a Docker image
   pinned to a known-good Torch + CUDA. Document the exact versions.
3. **CPU fallback**: DiffVG on CPU for 128×128 crops only — refine per-region,
   not whole-image. Slower to write, far more robust, and per-region refinement
   is arguably the right granularity anyway (a face is not improved by
   gradients from the sky).
4. **Alternative rasterizer** if DiffVG won't build: reimplement a small
   differentiable polygon rasterizer in pure PyTorch (anti-aliased coverage
   via signed-distance or a 4×4 supersampled box filter). For *polygon* tier
   this is ~200 lines and avoids the dependency entirely. Cubic Béziers can be
   flattened to polylines for the backward pass, then re-fitted forward — a
   "differentiate through the flattening" approximation. This is the fallback
   I'd actually bet on.
5. **Non-differentiable alternative**: coordinate descent / CMA-ES on control
   points with the fast self-renderer as the objective. Embarrassingly slow but
   needs zero exotic dependencies and works as a sanity check that the
   gradient's win is real.

### Acceptance

| Metric | Requirement |
|---|---|
| SSIM at matched expression count | ≥ baseline + 0.01 absolute, bootstrap CI excludes 0 |
| Segment count at matched SSIM (±0.005) | ≤ baseline − 10% |
| Runtime | < 60 s/image on the reference machine, else per-region mode only |
| Failure mode | Degenerate shapes detected and reverted; never ships a self-intersecting layer |

If it can't clear the first two, the writeup says so with the number.

---

## M5 — Saliency-weighted error budget

### Idea

Uniform ε spends the same geometric budget on a sky as on an eye. A per-region
ε (or per-region vertex cap) driven by importance should dominate uniform
allocation at equal total cost.

This is **not** a deep-learning idea at heart — it's an allocation problem, and
a good heuristic will beat a mediocre model. Build the heuristic first.

### Budget formulation

Given total segment budget `B`, and per-region importance `s_i`, allocate

```
ε_i = ε0 · (s_i)^(−p)          p ∈ [0.5, 1.5] swept
```

then greedily re-allocate: fit each region, compute its error contribution
`e_i`, and shift budget from regions with high `ε_i` and low `e_i` to regions
with low `ε_i` and high `e_i`, until convergence or `B` is exhausted. This
**error-greedy reallocation** is the actual algorithm; saliency is just the
initialization. It's a knapsack, and it should beat any static weighting.

### Saliency signals, cheapest first

1. **Edge density** — mean gradient magnitude in the region. Free, surprisingly
   effective.
2. **Local contrast / variance** — regions that are flat and low-contrast get
   looser ε. Also free.
3. **Region size prior** — tiny regions get *tighter* ε because a small error
   there is a large relative distortion, and they're cheap anyway.
4. **Face/eye detection** — `mediapipe` face mesh or OpenCV Haar. Cheap,
   high-value for portraits, and portraits are the canonical Desmos subject.
5. **A learned saliency model** (UMSI, DeepGaze, or a tiny CNN trained on our
   own SSIM-delta labels) — only if 1–4 leave measurable headroom.

Signal 5 is where "ML" actually lives, and it is the last thing to build, not
the first.

### Acceptance

| Metric | Requirement |
|---|---|
| SSIM at equal segment budget | > uniform ε by ≥ 0.005, CI excludes 0 |
| Portraits specifically | larger gain than corpus median (this is the claim) |
| Degenerate cases | no region gets ε below 0.3 or a vertex cap below 8 |

If the gain is < 0.005, report "saliency weighting does not pay for itself at
this budget" — a legitimate and useful negative result.

---

## Combined ablation table (target output of E8)

| Config | Expressions | Vertices | SSIM | Boundary IoU | ΔE |
|---|---|---|---|---|---|
| Flat fills only (no curves) | L | ΣV | | | |
| Potrace + uniform ε (baseline) | | | | | |
| + error-greedy reallocation | | | | | |
| + saliency init | | | | | |
| + DiffVG refinement | | | | | |
| + all | | | | | |

Each row is one number per corpus metric with a CI. This table *is* the
contribution; the pipeline is the vehicle.

---

## What would make me cut the ML stages

- DiffVG won't build reproducibly in a day. → fall back to the pure-PyTorch
  polygon rasterizer, or drop to coordinate descent.
- Refinement wins < 0.01 SSIM at matched count. → report as negative.
- Saliency wins < 0.005 SSIM at matched budget. → report as negative.
- Either stage adds > 60 s/image. → per-region only, or drop.

A negative result stated clearly is worth more than a marginal win buried in a
table. The baseline is the product; the ML is the science.
