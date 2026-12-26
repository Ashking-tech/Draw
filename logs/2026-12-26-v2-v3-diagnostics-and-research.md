# 2026-12-26 — v2/v3 diagnostics, oracle ceiling, and literature pivot

## Objective
Evaluate the upgraded v2 patch architecture (`anime_v3`) against the older
`anime_v2` checkpoint on validation, measure the patch-label oracle ceiling and
equal-curve-cap performance, and decide whether to keep scaling the pure patch
model or pivot to refinement/hybrid.

## Environment
- Local RTX 3050 6 GB Laptop GPU, CUDA PyTorch 2.14.1+cu130, Python 3.14 venv.
- Dataset: `data/real_patches/anime_v1/` (train 18,364 / val 2,770 / frozen
  test 1,855 patches; 100 frozen test hashes verified).
- Validation diagnostics: 150 images, all hashes verified; frozen test never
  used for tuning.

## v2 training runs
Architecture: `StrokeModelConfig` v2, ~6,993,993 params, stride-4 encoder
(16×16 tokens for 64 px), 6-layer transformer (`d_model=256`, 8 heads,
ff=1024), MLP head; sampled-curve loss, flip augmentation, dropout 0.05.

### Synthetic v2 milestones
- `checkpoints/synthetic_v2/milestone1/model.pt`: 400 steps, 20k patches,
  24.3 s; val loss 0.3229, coord L1 0.0578, exist acc 0.917, matched 0.83.
- `checkpoints/synthetic_v2/milestone3/model.pt`: 400 steps, 26.1 s;
  val loss 0.5070, coord L1 0.0685, exist acc 0.809, matched 1.91.
- `checkpoints/synthetic_v2/scaled/model.pt`: 2500 steps, 172.0 s;
  val loss 0.4844, coord L1 0.0535, bce 0.4309, exist acc 0.701,
  matched 4.07/patch.

### Real fine-tune `anime_v3`
Command:

```bash
.venv/bin/python scripts/train_synthetic.py \
  --architecture v2 --dropout 0.05 --curve-samples 12 --augment \
  --dataset real --data-dir data/real_patches/anime_v1 \
  --init-from checkpoints/synthetic_v2/scaled/model.pt \
  --steps 5000 --batch-size 32 --lr 3e-4 \
  --eval-every 500 --preview-samples 5 \
  --out checkpoints/real/anime_v3 --device cuda
```

- Time: 427.6 s; val loss 0.2116, coord L1 0.1126, bce 0.0989,
  exist acc 0.954, matched 8.96/patch.
- Note: 5000 steps × batch 32 = 160,000 samples ≈ 8.7 epochs over 18,364
  real patches (training loop is step-based, not epoch-based).

## Validation diagnostics

### Oracle ceiling and equal-curve caps (150 val images)
From `out/eval/diagnostics_val.json` (previous run, 488 s):

| method | cap | strokes | F1@2 | Chamfer |
|---|---:|---:|---:|---:|
| classical | 50 | 49.6 | 0.6341 | 3.105 px |
| classical | 100 | 98.0 | 0.7898 | 1.625 px |
| classical | 200 | 177.0 | 0.8966 | 0.941 px |
| oracle labels | 50 | 49.4 | 0.6506 | 2.926 px |
| oracle labels | 100 | 90.2 | 0.7598 | 1.785 px |
| oracle labels | 150+ | 96.1 | 0.7693 | 1.701 px |
| `anime_v2` | 100 | 88.0 | 0.6001 | 2.427 px |
| `anime_v2` | 150+ | 91.4 | 0.6046 | 2.395 px |

Interpretation: around 50–100 curves the learned model, not the patch/merge
ceiling, is the main bottleneck. At 200 curves the ≤10-stroke patch label cap
saturates the oracle around 96 curves, so the current patch representation
cannot match classical 200-curve quality.

### `anime_v3` quick diagnostics (threshold 0.5)
`out/eval/diagnostics_v3_quick.json`:

| method | cap | strokes | F1@1 | F1@2 | Prec@2 | Rec@2 | Chamfer |
|---|---:|---:|---:|---:|---:|---:|---:|
| classical | 50 | 49.6 | 0.5554 | 0.6341 | 0.9994 | 0.4799 | 3.105 px |
| classical | 100 | 98.0 | 0.7040 | 0.7898 | 0.9995 | 0.6664 | 1.625 px |
| classical | 150 | 141.5 | 0.7757 | 0.8604 | 0.9996 | 0.7648 | 1.140 px |
| `anime_v3` | 50 | 48.9 | 0.3465 | 0.5407 | 0.7913 | 0.4143 | 2.839 px |
| `anime_v3` | 100/150 | 63.7 | 0.3635 | 0.5634 | 0.7896 | 0.4419 | 2.607 px |

### `anime_v3` threshold 0.35
`out/eval/diagnostics_v3_t035.json`:

| method | cap | strokes | F1@2 | Chamfer |
|---|---:|---:|---:|---:|
| classical | 75 | 73.9 | 0.7287 | 2.139 px |
| `anime_v3` | 50 | 49.1 | 0.5426 | 2.777 px |
| `anime_v3` | 75/100/150 | 65.0 | 0.5657 | 2.543 px |

Raw candidate counts are similar (~168–172) for `anime_v2` and `anime_v3`, but
merge keeps only ~65 unique curves for v3 vs ~88 for v2. Lowering the threshold
barely changed the kept count, so this is not a confidence-calibration issue;
v3 produces more redundant/overlapping strokes that merge discards.

## Decision
- `anime_v3` is worse than `anime_v2` overall; best learned checkpoint remains
  `checkpoints/real/anime_v2/model.pt`.
- Stop scaling the pure patch-regression setup; do not train v3 further.
- Pivot to **post-prediction curve refinement** (and hybrid fallback).

## Literature findings
- **Deep Vectorization of Technical Drawings** (Egiazarian et al., 2020):
  patches + transformer + optimization refinement. Ablation on ABC: neural net
  alone IoU 65 vs neural net + refinement IoU 91. The refinement stage snaps
  predicted primitives to the raster and is the missing piece in our pipeline.
  https://arxiv.org/abs/2003.05471
- **End-to-End Line Drawing Vectorization** (AAAI 2022): autoregressive Bézier
  prediction with global context, imitating pen tracing.
  https://cdn.aaai.org/ojs/20379/20379-13-24392-1-2-20220628.pdf
- **Im2Vec / DiffVG**: differentiable rendering gives visual supervision for
  vector curves instead of only coordinate L1.
  https://geometry.cs.ucl.ac.uk/projects/2021/im2vec/
- **SketchForge** (2026): training-free test-time optimization of Bézier
  curves seeded from contours/attention.
  https://arxiv.org/abs/2611.00253
- **2D Gaussian Splatting for Bézier Spline Line Art Vectorization** (2026):
  state-of-the-art differentiable line-art vectorization direction.
  https://igl.ethz.ch/projects/2DGS-vectorization/Paper.pdf

## Next step
1. Implement a refinement stage after model prediction using the existing
   pure-PyTorch differentiable rasterizer (`src/dcomp/render/diffrender.py`):
   optimize predicted cubic control points against the XDoG line map with a
   visual/raster loss plus smoothness/overlap regularization, then merge/export.
2. Evaluate on validation only with `scripts/diagnose_anime.py` at equal curve
   caps (F1@2, Chamfer). Do not touch the frozen test set until validation
   improves.
3. If refinement is insufficient, implement hybrid: classical fitter generates
   candidate curves; learned model scores/merges/prunes them to fewer strokes.

## Limitations / notes
- Visual inspection of the demo confirmed the pure patch model output is
  choppy and misses lines on clean line art; this matches the low validation
  F1/recall and is not a viewer/CSS issue.
- Working tree has uncommitted v2/diagnostics changes; inspect/commit before
  starting the refinement work.
