# 2026-12-26 — real-patch training loader and frozen-test evaluation tooling

## Objective
Implement step 4 tooling without running the actual fine-tune:
- load prepared real patch pools for training/validation,
- fine-tune from a synthetic checkpoint via CLI,
- evaluate checkpoints + classical baseline on the frozen anime manifest
  with hash verification and Chamfer/F1 metrics.

## Changes
- `src/dcomp/ml/data/real_patches.py`
  - `load_patch_pool(path, max_patches=0, seed=0)` loads and validates
    `patches_{split}.npz` (`line_map` `(N,1,S,S)` float32, `strokes`
    `(N,10,4,2)` float32, `valid` `(N,10)` bool; non-empty, square patches,
    exact shapes). Optional deterministic subset cap.
- `scripts/train_synthetic.py`
  - Added `--dataset {synthetic,real}`, `--data-dir`
    (default `data/real_patches/anime_v1`), `--max-train-patches`,
    `--max-val-patches`.
  - Real mode loads `patches_train.npz` / `patches_val.npz`, validates patch
    size against `StrokeModelConfig` (64), ignores synthetic milestone
    counts (requires milestone 10), and supports `--init-from` for
    fine-tuning.
  - Checkpoint/metrics now record `dataset`, `data_dir`, actual train/val
    patch counts, and `patch_config=None` in real mode.
- `scripts/evaluate_anime.py`
  - Reads `data/real_patches/anime_v1/manifest.json`; verifies every SHA-256
    in the selected split before evaluation (fail on missing/mismatch).
  - Runs the same pipeline as the demo: resize max side 512 → XDoG →
    full-image vectorization (default threshold 0.5, join defaults,
    `max_strokes=200`) → render at width 1.6 → score against
    `line_map >= 0.25` (Chamfer, F1@1px/2px, precision/recall@2px).
  - Evaluates classical baseline (`threshold=0.35`, tolerance 1.5 px,
    same curve cap) and any `--model NAME=PATH` checkpoints; if no `--model`
    is given, auto-uses existing `synthetic` and `anime_v1` checkpoints.
  - Writes JSON report under `out/eval/` with per-image rows and mean/median
    summary; prints a compact table.
- Tests `tests/unit/test_real_patches_and_eval.py`
  - Patch pool validation/capping/determinism and bad archive rejection.
  - Model spec parsing, hash verification failures, summary math.
  - End-to-end tiny manifest evaluation with classical baseline (CPU).

## Verification
- `ruff check` / `ruff format --check` — passed.
- `pytest -q tests/unit/test_real_patches_and_eval.py
  tests/unit/test_real_dataset.py tests/unit/test_classical.py` — passed.
- `scripts/train_synthetic.py --help` and `scripts/evaluate_anime.py --help`
  show the new options.
- **The real fine-tune was intentionally not run.** No real checkpoint under
  `checkpoints/real/anime_v1/` exists yet, and no full frozen evaluation has
  been run.

## Next commands (not yet executed)
```bash
# Fine-tune from synthetic checkpoint
.venv/bin/python scripts/train_synthetic.py --dataset real \
  --data-dir data/real_patches/anime_v1 \
  --init-from checkpoints/synthetic/scaled/model.pt \
  --out checkpoints/real/anime_v1 --steps 600 --batch-size 32 --lr 2e-4 \
  --eval-every 100

# Evaluate fine-tuned + synthetic + classical on the frozen 100 test images
.venv/bin/python scripts/evaluate_anime.py --split test \
  --model synthetic=checkpoints/synthetic/scaled/model.pt \
  --model anime_v1=checkpoints/real/anime_v1/model.pt --max-strokes 200
```
