# 2026-12-26 — post-prediction cubic refinement (validation only)

## Objective
Implement training-free cubic refinement after patch-model prediction against
the XDoG line map using the differentiable rasterizer, and evaluate on the
validation split only. Frozen test untouched.

## Environment
- Local RTX 3050 6 GB, CUDA PyTorch 2.14.1+cu130, `.venv`.
- Dataset: `data/real_patches/anime_v1/manifest.json`, split `val` (150 images,
  hashes verified). Model: `checkpoints/real/anime_v2/model.pt`.

## Changes
- `src/dcomp/render/diffrender.py`: added vectorized `render_stroke_windows`
  (per-stroke local-window inverse-distance coverage) reusing the same cubic
  sampling and anti-aliased coverage math as `render_strokes`.
- `src/dcomp/ml/refine.py`: added `RefinementConfig` and `refine_strokes`.
  Optimizes control points with Adam against blurred XDoG crops within a
  fixed-window band around initial geometry; coarse-to-fine blur (2→1 px),
  anchor + curvature regularization, bounds projection.
- `src/dcomp/ml/inference.py`: `vectorize_line_map(..., refine_config=...)`
  refines after initial merge, then re-merges/dedupes/joins and applies cap.
- `scripts/diagnose_anime.py`: `--refine`, `--refine-steps` (24),
  `--refine-lr` (0.5 px), `--refine-window` (96), `--refine-band-px` (8).
- `tests/unit/test_refine.py`: window renderer parity + offset-line snap test.
- No model training or fine-tuning was run; this stage is optimization only.

## Validation results (150 val images, same caps/metrics)
| method | cap | strokes | F1@2 | Prec@2 | Rec@2 | Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| classical | 100 | 98.0 | 0.7898 | 0.9995 | 0.6664 | 1.625 px |
| anime_v2 | 100 | 88.0 | 0.6001 | 0.818 | 0.479 | 2.427 px |
| anime_v2 + refine | 100 | 78.8 | 0.6749 | 0.885 | 0.550 | 2.100 px |
| anime_v2 | 50 | 49.2 | 0.5217 | 0.822 | 0.388 | 3.228 px |
| anime_v2 + refine | 50 | 48.9 | 0.6120 | 0.885 | 0.474 | 2.694 px |

Refined output saturates at ~79 strokes; pipeline ~1.05 s/image (~0.95 s
refinement). Improvement is consistent across caps but recall still trails the
classical baseline (0.550 vs 0.666), so refinement alone is not yet sufficient
for the original fewer-strokes-vs-classical research question.

## Commands
```bash
.venv/bin/python scripts/diagnose_anime.py --split val --no-oracle \
  --model anime_v2=checkpoints/real/anime_v2/model.pt --refine \
  --out out/eval/diagnostics_val_refine.json \
  --plot out/eval/diagnostics_val_refine.png
.venv/bin/pytest -q   # 156 passed, 1 skipped
```

## Limitations / next
- Refinement is independent per stroke (no global overlap term; post-merge
  handles duplicates). Tuning `--refine-*` or adding recall-oriented terms
  (longer band/steps, weaker anchor) may narrow the remaining gap.
- Fallback hybrid remains: classical candidate curves + learned
  scoring/pruning/merging.
- Outputs: `out/eval/diagnostics_val_refine.json` / `.png`.
