# 2026-12-26 — real anime fine-tune (anime_v1 / anime_v2) and frozen test evaluation

## Objective
Fine-tune the synthetic patch model on `data/real_patches/anime_v1` and compare
synthetic-only, fine-tuned, and classical baseline on the frozen 100 test images.

## Environment
- Local RTX 3050 6 GB Laptop GPU (CUDA available), PyTorch 2.14.1+cu130.
- Train pools: 18,364 patches; val: 2,770; frozen test: 100 images / 1,855
  patches (test patches never used for training).
- Init checkpoint: `checkpoints/synthetic/scaled/model.pt`.

## Run 1 — `anime_v1` (600 steps)
Command:

```bash
.venv/bin/python scripts/train_synthetic.py --dataset real \
  --data-dir data/real_patches/anime_v1 \
  --init-from checkpoints/synthetic/scaled/model.pt \
  --out checkpoints/real/anime_v1 \
  --steps 600 --batch-size 32 --lr 2e-4 --eval-every 100
```

- Time: 32.0 s on GPU; 3,099,337 params.
- Train loss 0.3428 → 0.2317; val loss 0.2348 (coord L1 0.1206, existence
  accuracy 0.953, matched 8.96 strokes/patch).

## Run 2 — `anime_v2` (continuation, 3000 steps)
Continued from `checkpoints/real/anime_v1/model.pt` with lr 3e-4, batch 32,
eval every 500; out `checkpoints/real/anime_v2`.

- Time: 126.2 s on GPU.
- Train loss 0.2903 → ~0.20; val loss 0.2066 (coord L1 0.1137, existence
  accuracy 0.955, matched 8.96 strokes/patch).
- Validation coordinate error plateaued around 0.112–0.114 after ~2k steps.

## Frozen test evaluation
`scripts/evaluate_anime.py --split test ... --max-strokes 200 --device cuda`
verified all 100 test SHA-256 hashes before scoring. Mean over 100 images,
same XDoG target mask (`line_map >= 0.25`), stroke width 1.6:

| method | strokes | F1@1px | F1@2px | Chamfer | mean ms |
|---|---:|---:|---:|---:|---:|
| classical baseline | 176.7 | 0.8307 | 0.9090 | 0.798 px | 116.0 |
| synthetic-only | 75.4 | 0.3498 | 0.5406 | 2.723 px | 59.9 |
| anime_v1 (600 steps) | 72.2 | 0.3838 | 0.5809 | 2.447 px | 61.3 |
| anime_v2 (3600 steps total) | 93.2 | 0.4116 | 0.6010 | 2.368 px | 54.0 |

Reports: `out/eval/anime_v1.json`, `out/eval/anime_v2.json` (gitignored).
Checkpoints + previews: `checkpoints/real/anime_v1/`, `checkpoints/real/anime_v2/`
(gitignored).

## Observations / limitations
- Fine-tuning clearly helps over synthetic-only: F1@2 +0.060, Chamfer
  −0.355 px for v2. v2 is also better than v1 across all metrics.
- The learned model uses roughly half the curves of the classical baseline
  (93 vs 177) and is much faster, but its visual error is still far higher
  (F1@2 0.601 vs 0.909; Chamfer 2.37 vs 0.80 px).
- Patch preview overlay shows partial line alignment, but the model still
  merges/misplaces many strokes; dense labels (~9/10 active) make real-patch
  prediction much harder than synthetic patches.
- Validation coord L1 plateau (~0.114) suggests 600–3600 steps at current
  capacity are underfitting or capacity/label resolution is limiting; more
  training may give diminishing returns. No test-based tuning was done beyond
  reporting these runs.

## Next options
- Tune inference confidence threshold/merge params on **validation** only and
  then re-check frozen test once.
- Train longer or with a larger model / more capacity; consider weighting
  coordinate loss, hard-example sampling, or less dense patch labels.
- Compare error vs stroke count curves and inspect worst test images.
- Eventually wire the chosen checkpoint into the demo UI.
