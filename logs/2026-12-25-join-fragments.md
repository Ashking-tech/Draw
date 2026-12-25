# 2026-12-25 — endpoint/tangent fragment joining + smarter stroke cap

## Objective
Reduce broken stroke fragments across patch seams and stop tiny noise marks
from consuming the 200-curve Desmos budget, without adding training data.

## Environment
- Local `.venv`, CPU inference with `checkpoints/synthetic/scaled/model.pt`.
- Smoke samples only (`assets/samples/`); no frozen real-image eval set yet.

## Changes
- `src/dcomp/ml/merge.py`
  - Added `fit_cubic_to_polyline`: chord-length least-squares cubic fit with
    fixed endpoints and residual reporting.
  - Dedupe still removes overlapping-patch duplicates (`2.5 px`, min length
    `1.5 px`); kept strokes are then greedily chained when two endpoints are
    within `14 px` and their outward/forward tangents are within `25°`.
  - Each candidate join refits the concatenated fragments to one cubic and
    rejects fits with max residual > `3 px` or wild control-point span.
  - Endpoint spatial grid limits neighbour scans; optimized float checks cut
    joining from seconds to roughly tens–hundreds of ms per image.
  - Final stroke selection/cap ranks by sampled length × existence (then
    length), dropping short noise before long useful strokes.
  - New validation for join parameters; `join_gap_px=0` disables joining.
- `src/dcomp/ml/inference.py`
  - Exposes join parameters (`join_gap_px`, `join_max_angle_deg`,
    `join_max_fit_error_px`) and forwards them to `merge_patch_strokes`.
  - Clamps refitted controls to image bounds before building canonical
    `StrokeDocument` (seam refits can overshoot near borders).
- `web/demo/demo.js`
  - Curves note now says `joined/removed` for raw-minus-kept difference.

## Tuning observations (smoke samples, max 200 curves)
Grid over gap/angle/fit-error showed consistent improvements over dedupe-only:
- `lineart`: 146 → 81 curves; F1@2px 0.612 → 0.636; Chamfer 2.40 → 2.34 px.
- `logo`: 200 curves capped; F1@2px 0.363 → 0.520; Chamfer 6.85 → 2.96 px.
- `graphic`: F1@2px 0.553 → 0.741; Chamfer 8.13 → 1.81 px.
- `portrait`: F1@2px 0.248 → 0.464; Chamfer 7.47 → 3.37 px.
- Merge time after grid optimization: ~50 ms lineart, ~140 ms logo, ~210 ms
  graphic, ~290 ms portrait.
- A more aggressive `18 px / 20° / 3 px` config scored slightly higher on
  these smoke images but was not chosen as default to avoid bridging unrelated
  nearby shapes on anime art.

## Verification
- `.venv/bin/ruff check src tests scripts` — passed.
- `.venv/bin/pytest -q` — full suite passed (1 optional skipped).
- `.venv/bin/lint-imports` — architecture kept.
- Headless Chrome on temporary demo server (`:8767`): lineart processed into
  81 curves (157 raw, 76 joined/removed); Plot in Desmos opened iframe with
  81 expressions, `window.__CALC__` present, `window.__RENDER_DONE__ === true`,
  no console errors.

## Limitations / next
- Joining parameters were chosen on smoke samples only.
- Real anime line art still needs the frozen 100-image eval set, a classical
  cubic-fit baseline, and allowed-art fine-tuning before reporting
  error-vs-stroke results.
