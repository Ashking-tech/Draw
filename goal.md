# Goal and implementation decisions

Companion to [`plan.md`](plan.md). `plan.md` is the product plan; this file
records the concrete decisions we are implementing.

## Goal

Upload an anime image and see it plotted as clean black line art on a Desmos
graph using cubic Bézier curves predicted by a small model we train. The
research question is whether the learned model can match classical curve-fitting
visual error with fewer strokes.

## Scope (v1)

- Black lines, fixed output stroke width, still images.
- Existing colored fill pipeline remains a fallback; its region edges are not
  used as line-art labels.
- No color, shading, variable width, or video.

## Decided contracts

1. **Stroke JSON** (`src/dcomp/ir/strokes.py`)
   ```json
   {
     "version": 1,
     "image_width": 512,
     "image_height": 512,
     "strokes": [
       [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]
     ]
   }
   ```
   - Full-image coordinates are pixels: `(0, 0)` top-left, x in `[0, W-1]`,
     y in `[0, H-1]`, **y-down**. The emitter flips y via the graph coordinate
     transform.
   - Each stroke is exactly one cubic Bézier. Straight lines use collinear
     control points at 1/3 and 2/3. Closed shapes are chained cubics.
   - No confidence field in canonical JSON; confidence is internal and
     low-confidence strokes are dropped before export.
   - Patch labels are normalized `[0, 1]` relative to the 64×64 patch.

2. **Patch / tiling**
   - Patch: 64×64 px, 8 px overlap, stride 56 px.
   - For arbitrary-size inference, regular origins are multiples of 56; the
     final patch in each axis is shifted so it ends at the image edge (no
     oversized padding). Images smaller than 64 px are padded to 64×64.
   - Line maps are tiled directly at working resolution.

3. **Stroke budget per patch**
   - Output has 10 queries, each = 8 coordinates + 1 existence logit.
   - Synthetic generator is capped at 10 active strokes per patch; extra
     generated candidates are dropped before rendering labels.
   - For dense real patches, prune to the 10 most important strokes (length /
     coverage) for the first model; revisit the cap after measuring real patch
     density on the frozen test set.

4. **Fixed output width vs. input variation**
   - Model and emitter always produce fixed-width black strokes.
   - Synthetic inputs may vary line thickness, small noise, and gaps so the
     model is robust; ground-truth geometry stays exact.

5. **Line extraction**
   - Implement and evaluate **XDoG offline first**.
   - Anime2Sketch is optional later if XDoG misses soft lines and using its
     weights is acceptable. No external pretrained model is required for v1.

6. **Frozen test set**
   - Collect 100 openly licensed / CC0 anime-style still images later in Phase 4.
   - Store them under gitignored `data/eval/` with a committed manifest of
     filenames and SHA-256 hashes. Never train or tune on them.
   - Until curated, `assets/samples/` is for smoke tests only.

7. **Demo / Desmos key**
   - Start with a minimal local demo using the existing generated `viewer.html`
     pattern; extend the local studio/server with upload + plot later.
   - `DESMOS_API_KEY` is read from the environment/`.env` server-side and
     injected into locally generated HTML only. Never commit `.env`, keys, or
     generated `viewer.html`.

8. **Replace the old whole-image M4.1 synthetic contract**
   - Remove the old `256×256`, 160-stroke whole-image generator, scripts, tests
     and shards when the patch pipeline lands.
   - Keep the pure-PyTorch differentiable rasterizer
     (`src/dcomp/render/diffrender.py`) and reuse/adapt it.

9. **Training hardware**
   - **Local GPU is primary:** this machine has an NVIDIA RTX 3050 6 GB and
     CUDA-enabled PyTorch, which is sufficient for a 2–5M parameter model on
     64×64 patches. Train, debug and evaluate synthetic runs locally.
   - **Colab is optional/backup:** use it for longer sweeps or if a larger model
     / higher resolution is needed. Keep the same seeded configs and checkpoint
     format so either machine can resume.

## Implementation status

- [x] Decisions recorded (`goal.md`)
- [x] Phase 0: stroke JSON contract (`src/dcomp/ir/strokes.py`), canonical
      differentiable rasterizer wrapper, Chamfer + precision/recall at 1–2 px
      (`score-strokes` CLI)
- [x] Phase 1: stroke-JSON → Desmos emitter, viewer generation, hand-written
      sample JSON (`assets/samples/hand_strokes.json`), CLI (`plot-strokes`),
      and curve-count benchmark
- [x] Phase 2 foundations: 64×64/≤10 synthetic patch generator (curves,
      junctions, short marks, mixed, empty), 3.10M-parameter CNN + 10-query
      transformer, Hungarian + bidirectional L1 + BCE losses, deterministic
      local-GPU training script
- [x] Phase 2 overfit check: 100 training patches / 64 val patches, 500 steps
      on local RTX 3050 (73 s). Train loss fell from 0.90 to 0.40
      (coordinate L1 0.052 on the train step); val loss 0.73 / coord L1 0.078
      with rough but recognizable val strokes (overfit expected; scaling next).
- [ ] Phase 2 milestones (1 → 3 → 10 strokes) and scaled training run
- [ ] Phase 3: XDoG line map, tiled inference, seam merge/dedupe, upload demo
- [ ] Phase 4: freeze 100-image test set, centerline classical baseline,
      allowed-art fine-tune, error-vs-stroke plot
- [ ] Phase 5: clean demo, README/report with failure cases

## Measured Desmos curve budget (Phase 1)

`scripts/benchmark_desmos_curves.py` on 900×600 headless Chrome, measuring the
synchronous `setExpressions` UI-thread blocking call (the reliable lag signal;
the screenshot after two rAFs is ~60–85 ms up to 400 curves):

| curves | blocking `setExpressions` call |
|---:|---:|
| 10 | 41 ms |
| 50 | 135 ms |
| 100 | 260 ms |
| 200 | 639 ms |
| 400 | 1236 ms |

Working target for the first end-to-end demo: keep a single graph under about
**100–200 curves**; 100 is smooth-ish (~0.26 s update), 200+ is noticeably slow
(~0.64 s). This is a budgeting input for merging/pruning full-image strokes.

## Local commands

```bash
# Phase 0: score a stroke JSON against a target line image
.venv/bin/dcomp score-strokes assets/samples/hand_strokes.json \
  --target assets/samples/hand_strokes_target.png

# Phase 1: emit LaTeX and viewer.html for hand-written strokes
.venv/bin/dcomp plot-strokes assets/samples/hand_strokes.json -o out/stroke-demo

# Phase 2: smoke/overfit run on fixed patches
.venv/bin/python scripts/train_synthetic.py --train-patches 100 --steps 300

# tests
.venv/bin/pytest -q
```
