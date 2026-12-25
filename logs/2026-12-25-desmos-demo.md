# 2026-12-25 — upload demo → Desmos end-to-end log

## Objective
Close the remaining Phase 3 gap: let the local before/after upload demo plot the
model's merged cubic strokes on Desmos using the existing stroke emitter/viewer,
without exposing the API key outside locally served generated HTML.

## Environment
- Local host; `.env` contains `DESMOS_API_KEY` (not printed/committed).
- Demo server tested on `127.0.0.1:8767` because another demo server was already
  listening on 8766.
- Headless system Chrome via Playwright (`channel="chrome"`, `--no-sandbox`).

## Changes
- `src/dcomp/studio/demo.py`
  - `DemoState` accepts optional `api_key` / reads `DESMOS_API_KEY` from env,
    reports only `desmos: {available: bool}` in health/process JSON.
  - Processes now default to `max_strokes=200` so the before/after PNG and
    Desmos graph use the same capped stroke set (practical Desmos target
    100–200 curves).
  - Stores recent processed stroke documents in a bounded in-memory LRU
    (32 entries) and returns `plot_id` / `plot_url` in `/api/process`.
  - Adds `GET /plot?id=...`: emits expressions with
    `emit_stroke_document` and renders HTML with `render_stroke_viewer_html`,
    embedding the server-side key only in that viewer response
    (`Cache-Control: no-store`, `Referrer-Policy: no-referrer`).
  - Missing key returns HTTP 503; unknown plot id returns 404.
- `src/dcomp/cli.py`
  - `dcomp demo` accepts `--api-key` (defaults to `DESMOS_API_KEY` loaded from
    `.env`) and prints only whether Desmos plotting is enabled.
- `web/demo/{index.html,demo.css,demo.js}`
  - New “Plot these curves on Desmos” card with `Plot in Desmos` toggle,
    lazy iframe `/plot?id=...`, and `Open full graph ↗` link.
  - Disabled state + note when `DESMOS_API_KEY` is missing; reset closes the
    iframe and clears its `src`.
  - Curves stat distinguishes duplicate removal from Desmos cap.
- `tests/unit/test_demo.py`
  - Tests health/process responses do not contain the key; `/plot?id=...`
    returns generated viewer HTML with the key + expressions; unknown plot id
    returns 404; missing key raises `RuntimeError` from `plot_html`.

## Verification
- `.venv/bin/ruff check src tests scripts` — passed.
- `.venv/bin/pytest -q` — full suite passed, one optional skipped.
- `.venv/bin/lint-imports` — layered architecture kept.
- Headless Chrome against `http://127.0.0.1:8767/`:
  - lineart sample produced 146 curves (157 raw, 11 merged duplicates);
    Plot button enabled with `.env` key.
  - Clicking `Plot in Desmos` opened iframe `/plot?id=...`; inside frame
    `window.__CALC__` existed, `window.__RENDER_DONE__ === true`,
    `window.__EXPRESSIONS__.length == 146`, error box hidden, no console
    errors; real Desmos graph visibly drew the curves.
  - Clicking again hid the panel and removed iframe `src`.
  - Second UI pass: reset, upload `logo.png` (200 curves capped from 373 raw),
    zero console errors.

## Limitations / next
- Desmos graph currently includes the expression list and all 200 curves;
  endpoint/tangent joining across seams would reduce broken fragments and
  stroke count.
- Stroke selection for the cap is still ordered by existence confidence, not
  coverage/length; tuning that ordering is part of the next quality pass.
- Phase 4 (frozen 100-image eval set, classical baseline, allowed-art
  fine-tune) has not started.
