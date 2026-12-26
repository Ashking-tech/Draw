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
   - Current `dcomp demo` serves a minimal local before/after upload page
     (`web/demo/`): upload or sample -> XDoG line map -> tiled model ->
     merged strokes -> original/model/line-map PNGs, stats, PNG/JSON download.
   - `Plot in Desmos` embeds a per-result graph generated server-side with the
     existing stroke emitter/viewer (`/plot?id=...`), capped at 200 curves for
     responsive updates. The API key is injected only into that generated page;
     health/process JSON never contains it. Generated viewer files are never
     served by the studio UI.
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

10. **Seam merging, fragment joining, and stroke cap**
    - Overlapping-patch duplicates are removed by bidirectional mean distance
      (`2.5 px` default); strokes shorter than `1.5 px` are dropped.
    - Greedy fragment joining connects endpoint pairs with gap ≤ `14 px` and
      tangent mismatch ≤ `25°`, refits the combined polyline to one cubic
      Bézier (max residual ≤ `3 px`), rejects wild control-point spans, then
      clamps controls to image bounds.
    - Final cap (demo: `200` curves) ranks by sampled length × existence so
      tiny noise marks are dropped before longer useful strokes.

11. **Classical baseline and real-image labels**
    - XDoG line map → threshold (`0.35`) → remove tiny components (`12 px`) →
      skeletonize → trace pixel graph with junction clusters and no staircase
      diagonal shortcuts → smooth/resample paths → recursive fixed-endpoint
      cubic fitting (`1.5 px` default deviation tolerance), longest-stroke cap.
    - Outputs the same canonical `StrokeDocument` JSON as the model; CLI
      `dcomp classical IMAGE -o out/classical/strokes.json`.
    - Doubles as the classical baseline for Phase 4 comparison and as a way
      to create cubic training labels from allowed real art.

12. **Real anime split and pilot patch dataset (`anime_v1`)**
    - Source `data/anime_images`: 231 show folders / 82,960 JPGs, left
      untouched. Split by whole show with seed `0`:
      206 train shows → 1,000 images, 10 val shows → 150 images,
      15 held-out test shows → 100 images; zero show overlap.
    - `scripts/prepare_anime_dataset.py` extracts XDoG line maps and uncapped
      classical cubic labels per image, tiles 64×64 stride-56 patches, keeps
      top 10 longest clipped strokes touching each patch, and writes
      `patches_{train,val,test}.npz` + `manifest.json` +
      `test_hashes.sha256` under gitignored `data/real_patches/anime_v1/`.
    - Generated counts: train 18,364 patches (17,713 non-empty, 651 empty),
      val 2,770 (2,661 non-empty, 109 empty), test 1,855 (1,802 non-empty,
      53 empty). All 100 test SHA-256 hashes verified; dataset ~165 MB.
    - Empty patches are intentionally rarer than the 10% target because real
      anime frames have ink almost everywhere. Patch labels are dense (mean
      8.9–9.1 of 10 slots active) and are for fine-tuning; train/val only.

13. **Research pivot: refinement / hybrid after pure patch-model plateau**
    - The v2 architecture (`~7.0M` params, stride-4 encoder, 6-layer
      transformer, sampled-curve loss, flip augmentation, dropout) was trained
      on synthetic patches and fine-tuned on real patches as `anime_v3`.
    - Validation diagnostics showed `anime_v3` is worse than `anime_v2`:
      at cap 100, `anime_v3` keeps only ~64 curves (F1@2 ~0.563, Chamfer
      ~2.61 px) while `anime_v2` keeps ~88–91 curves (F1@2 ~0.600–0.605,
      Chamfer ~2.40 px). Lowering the existence threshold to 0.35 barely
      changed it (~65 curves), and raw candidate counts are similar (~170);
      merge collapses more v3 strokes as redundant/overlapping.
    - Best learned checkpoint remains `checkpoints/real/anime_v2/model.pt`.
      Stop scaling the pure patch-regression setup; do not train v3 further.
    - Literature review points to the missing stage: **post-prediction curve
      refinement against the raster line map**, plus hybrid fallback.
      - *Deep Vectorization of Technical Drawings* (Egiazarian et al., 2020):
        patches + transformer + optimization refinement; ablation NN alone
        IoU 65 vs NN + refinement IoU 91 on ABC.
        https://arxiv.org/abs/2003.05471
      - *End-to-End Line Drawing Vectorization* (AAAI 2022): autoregressive
        Bézier prediction with global context.
        https://cdn.aaai.org/ojs/20379/20379-13-24392-1-2-20220628.pdf
      - *Im2Vec / DiffVG*: differentiable rendering gives visual supervision
        for vector curves. https://geometry.cs.ucl.ac.uk/projects/2021/im2vec/
      - *SketchForge* (2026): training-free test-time optimization of Bézier
        curves. https://arxiv.org/abs/2611.00253
      - *2D Gaussian Splatting for Bézier Spline Line Art Vectorization*
        (2026): differentiable line-art vectorization direction.
        https://igl.ethz.ch/projects/2DGS-vectorization/Paper.pdf
    - **Next implementation step:** add a refinement stage after model
      prediction using the existing pure-PyTorch differentiable rasterizer
      (`src/dcomp/render/diffrender.py`): optimize predicted cubic control
      points against the XDoG line map (visual/raster loss + smoothness /
      overlap regularization), then merge/export. Evaluate on validation only
      first; do not touch the frozen test set until validation improves.
    - **Fallback if refinement is insufficient:** hybrid pipeline — classical
      fitter generates strong candidate curves, learned model scores/merges/
      prunes them down to fewer strokes. Classical baseline is already much
      stronger visually (validation cap 100: F1@2 ~0.790, Chamfer ~1.63 px;
      frozen test: F1@2 0.909, Chamfer 0.80 px).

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
- [x] Phase 2 milestones (1 → 3 → 10 strokes) and scaled training run:
      5000 train / 128 val synthetic patches; milestone-1/3/10 chain plus a
      1500-step continuation (3.10M params, local RTX 3050). Final checkpoint
      `checkpoints/synthetic/scaled/model.pt` (gitignored); val coord L1
      0.0439, existence acc 0.742, matched 3.98 strokes/patch (rough synthetic
      predictions; still fragmented on real images).
- [x] Phase 3 end-to-end on real images: XDoG line map (`trace/xdog.py`),
      tiled 64×64 stride-56 patch inference, seam dedupe + endpoint/tangent
      fragment joining (`ml/inference.py`, `ml/merge.py`), minimal local
      before/after upload demo (`dcomp demo`, `web/demo/`), and `Plot in
      Desmos` via existing stroke emitter/viewer. Smoke on
      `assets/samples/lineart.png`: 42 patches, 157 → 81 kept curves plotted
      on Desmos, F1@2px 0.636, Chamfer 2.34 px vs extracted lines
      (~70 ms inference + ~50 ms merge on CPU after warm-up). On smoke samples
      `logo` / `graphic` / `portrait`, joining improved F1@2px from
      0.36→0.52 / 0.55→0.74 / 0.25→0.46; these are smoke tests only, not the
      frozen eval set. Real-image quality (especially anime line art) still
      needs allowed-art fine-tuning in Phase 4.
- [ ] Phase 4 (partial): classical baseline implemented
      (`fit/classical.py`, shared `fit/cubic.py`, CLI `dcomp classical`).
      Smoke comparison at ≤200 curves vs XDoG-extracted target lines:
      `lineart` baseline 58 strokes F1@2px 0.998 / Chamfer 0.26 px vs model
      81 strokes 0.636 / 2.34 px; `logo` 200 → 0.955 / 0.57 vs 188 → 0.520 /
      2.96; `graphic` 57 → 0.955 / 0.48 vs 196 → 0.741 / 1.81; `portrait`
      200 → 0.757 / 2.00 vs 200 → 0.464 / 3.37. These are smoke samples only.
      Real dataset prepared: show-disjoint 1,000/150/100 images and 18,364/
      2,770/1,855 patches in gitignored `data/real_patches/anime_v1/` (100
      frozen test hashes verified). Real-patch training support implemented
      (`load_patch_pool`, `train_synthetic.py --dataset real`) and frozen
      evaluation script added (`scripts/evaluate_anime.py`, hashes + models +
      classical baseline, Chamfer/F1@1–2px).
      Fine-tuned on local RTX 3050: `anime_v1` (600 steps, 32 s: val coord L1
      0.1206, exist acc 0.953) and `anime_v2` (continued 3000 steps, 126 s:
      val coord L1 0.1137, exist acc 0.955, plateaued). Frozen test (100
      images, ≤200 strokes): classical 176.7 strokes F1@2 0.909 / Chamfer
      0.80 px; synthetic-only 75.4 / 0.541 / 2.72 px; `anime_v1` 72.2 / 0.581
      / 2.45 px; `anime_v2` 93.2 / 0.601 / 2.37 px. Fine-tuning helps but is
      still far below baseline. Remaining: tune on validation, improve model/
      labels or training, error-vs-stroke plot, wire chosen checkpoint to demo
      - Validation diagnostics (`scripts/diagnose_anime.py`, 150 val images,
        hashes verified) measured the patch-label oracle ceiling and equal
        curve caps: at cap 100 classical F1@2 0.790 / Chamfer 1.63 px;
        oracle labels 0.760 / 1.79 px (saturates ~96 curves, 0.769 / 1.70 px);
        `anime_v2` 0.600 / 2.43 px (saturates ~91 curves, 0.605 / 2.40 px).
        At 50–100 curves the learned model, not the patch/merge ceiling, is
        the main bottleneck; at 200 curves the ≤10-stroke patch label cap
        prevents matching classical quality.
      - v2 architecture trained: synthetic milestones 1/3/scaled and real
        fine-tune `checkpoints/real/anime_v3/model.pt` (val coord L1 0.1126,
        exist acc 0.954, matched 8.96/patch; 427.6 s). Validation quick
        diagnostics: `anime_v3` cap 50 F1@2 0.541 / Chamfer 2.84 px, cap
        100/150 0.563 / 2.61 px (only 63.7 curves); threshold 0.35 gives
        65.0 curves, 0.566 / 2.54 px. Worse than `anime_v2` overall; best
        learned checkpoint remains `checkpoints/real/anime_v2/model.pt`.
      - Pivoted to post-prediction curve refinement / hybrid (see decision
        13). Implemented `src/dcomp/ml/refine.py` + local-window batched
        rasterizer `render_stroke_windows` in `diffrender.py`; refinement is
        training-free, optimizes predicted cubics against blurred XDoG line map
        within a band, then re-merges. Validation (150 images, val only; frozen
        test untouched): `anime_v2` cap 100 F1@2 0.6001→0.6749, Chamfer
        2.427→2.100 px, strokes 88.0→78.8, precision@2 0.818→0.885,
        recall@2 0.479→0.550; cap 50 F1@2 0.5217→0.6120, Chamfer
        3.228→2.694 px. Pipeline ~1.05 s/image (refinement ~0.95 s); classical
        cap 100 remains stronger (F1@2 0.790 / Chamfer 1.625). Next: tune
        refinement or hybrid classical candidates + learned pruning.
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

# Phase 2: scaled milestone chain (see logs/2026-12-25-phase2-3.md)
.venv/bin/python scripts/train_synthetic.py --train-patches 5000 --val-patches 128 \
  --milestone 1 --steps 250 --batch-size 32 --lr 1e-3 \
  --out checkpoints/synthetic/milestone1
.venv/bin/python scripts/train_synthetic.py --train-patches 5000 --val-patches 128 \
  --milestone 3 --steps 250 --batch-size 32 --lr 8e-4 \
  --init-from checkpoints/synthetic/milestone1/model.pt \
  --out checkpoints/synthetic/milestone3
.venv/bin/python scripts/train_synthetic.py --train-patches 5000 --val-patches 128 \
  --milestone 10 --steps 700 --batch-size 32 --lr 8e-4 \
  --init-from checkpoints/synthetic/milestone3/model.pt \
  --out checkpoints/synthetic/scaled

# Phase 3: local before/after upload demo (uses newest scaled checkpoint)
.venv/bin/dcomp demo --port 8766 --device cpu

# Phase 4: classical baseline -> stroke JSON + smoke score
.venv/bin/dcomp classical assets/samples/lineart.png \
  -o out/classical/lineart.json --tolerance 1.5 --max-strokes 200

# Phase 4: curate show-disjoint anime split + classical patch labels
.venv/bin/python scripts/prepare_anime_dataset.py --workers 6

# Phase 4: real-patch fine-tune (NOT RUN YET)
.venv/bin/python scripts/train_synthetic.py --dataset real \
  --data-dir data/real_patches/anime_v1 \
  --init-from checkpoints/synthetic/scaled/model.pt \
  --out checkpoints/real/anime_v1 --steps 600 --batch-size 32 --lr 2e-4 \
  --eval-every 100

# Phase 4: frozen-test evaluation against baseline (NOT RUN YET)
.venv/bin/python scripts/evaluate_anime.py --split test \
  --model synthetic=checkpoints/synthetic/scaled/model.pt \
  --model anime_v1=checkpoints/real/anime_v1/model.pt --max-strokes 200

# tests
.venv/bin/pytest -q
```

## Next thread handoff

- Read this file and `logs/2026-12-26-v2-v3-diagnostics-and-research.md`.
- Best learned checkpoint: `checkpoints/real/anime_v2/model.pt` (gitignored).
- Demo with best learned model:
  ```bash
  .venv/bin/dcomp demo --checkpoint checkpoints/real/anime_v2/model.pt --device cuda
  ```
- Do **not** train `anime_v3` further; it lost to `anime_v2` on validation.
- Do **not** tune on or run the frozen test set until validation improves.
- Post-prediction refinement implemented and validated (`src/dcomp/ml/refine.py`,
  `scripts/diagnose_anime.py --refine`); validation cap 100: F1@2 0.6749,
  Chamfer 2.100 px (from 0.6001 / 2.427). Frozen test still untouched. Next:
  tune refinement (recall 0.55 vs classical 0.67) or implement hybrid
  classical candidates + learned pruning/merging.
- Working tree may contain uncommitted v2/diagnostics changes
  (`scripts/diagnose_anime.py`, `scripts/train_synthetic.py`,
  `scripts/prepare_anime_dataset.py`, `src/dcomp/ml/...`,
  `tests/unit/test_stroke_model.py`); inspect/commit before starting.
