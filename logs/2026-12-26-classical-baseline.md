# 2026-12-26 — classical baseline (threshold → skeleton → cubic fit)

## Objective
Build the Phase 4 classical baseline required for comparison and for making
real-image cubic training labels, using the existing canonical stroke JSON
contract.

## Environment
- Local `.venv`; CPU only; smoke samples under `assets/samples/`.
- No frozen 100-image test set yet.

## Changes
- `src/dcomp/fit/cubic.py`
  - Shared open-curve primitives: `sample_cubic_curve` and
    `fit_cubic_to_polyline` (fixed-endpoint chord-length least-squares fit).
  - `dcomp.ml.merge` now imports the shared fit function (still re-exported).
- `src/dcomp/fit/classical.py`
  - `ClassicalBaselineConfig`: XDoG threshold, deviation tolerance, min
    component/stroke lengths, smoothing sigma, resampling step, max depth,
    max strokes.
  - `vectorize_classical_image`: RGB → XDoG line map → threshold → tiny
    component removal → skeletonize (`skimage.morphology.skeletonize`) →
    pixel graph tracing with junction clusters (avoids staircase diagonal
    triangle shortcuts) → open/closed path smoothing + resampling → recursive
    fixed-endpoint cubic fitting until the max deviation is under tolerance.
  - Closed cycles are split into two arcs before recursive cubic fitting.
  - Output is sorted longest-first, clipped to image bounds, capped, and
    returned as a canonical `StrokeDocument`.
  - Also exposes `vectorize_classical_line_map` and
    `vectorize_classical_mask`, so the same fitter can produce labels from
    allowed real line maps.
- `src/dcomp/cli.py`
  - New `dcomp classical IMAGE -o strokes.json` command with
    `--threshold`, `--tolerance`, `--max-strokes`, `--max-side`, and internal
    smoke scoring against the XDoG target mask.
- Tests: `tests/unit/test_classical.py` (rectangle fit, open line, junction
  cross, empty/noise filtering, XDoG line map/image paths, validation, config)
  and CLI tests for help + stroke output.

## Smoke comparison (≤200 curves, scored vs XDoG mask ≥ 0.25)

| sample | baseline strokes | baseline F1@2px | baseline Chamfer | model strokes | model F1@2px | model Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| lineart | 58 | 0.9977 | 0.258 px | 81 | 0.6356 | 2.336 px |
| logo | 200 | 0.9550 | 0.566 px | 188 | 0.5199 | 2.962 px |
| graphic | 57 | 0.9546 | 0.481 px | 196 | 0.7408 | 1.810 px |
| portrait | 200 | 0.7566 | 2.002 px | 200 | 0.4635 | 3.370 px |
| landscape | 200 | 0.5501 | 3.405 px | 192 | 0.4746 | 3.011 px |
| texture | 200 | 0.9232 | 0.717 px | 200 | 0.4189 | 3.767 px |
| text | 92 | 0.9373 | 0.763 px | 112 | 0.4886 | 3.034 px |

`dcomp classical assets/samples/lineart.png` took ~66–79 ms and wrote 58
strokes; `logo` took ~179 ms. These are smoke samples only, not a frozen test
set, and the target mask is derived from XDoG (which favors the skeleton
baseline).

## Verification
- `.venv/bin/ruff check src tests scripts` — passed.
- `.venv/bin/ruff format --check src tests scripts` — passed.
- `.venv/bin/pytest -q` — full suite passed (1 optional skipped).
- `.venv/bin/lint-imports` — architecture kept.

## Limitations / next
- Baseline is optimized for matching the XDoG mask; visual preference/semantic
  line quality still needs human inspection on real anime art.
- Parameters (threshold 0.35, tolerance 1.5 px, cap 200) were chosen on smoke
  samples only.
- Next: freeze the 100-image openly licensed/CC0 eval set, then use
  `vectorize_classical_image` to build real-image training patches and
  fine-tune the learned model; finally plot error vs stroke count.
