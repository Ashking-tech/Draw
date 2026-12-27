# Draw (dcomp) — Image to Desmos Curves

Turn a raster line drawing or anime still into clean, fixed-width black cubic Bézier curves and plot them on a [Desmos](https://www.desmos.com/) graph.

**Research question:** can a small trained stroke model reach the visual error of classical curve fitting with fewer strokes?

This repository contains the full experimental pipeline: a stroke JSON contract, a pure-PyTorch differentiable rasterizer, a synthetic patch generator and trained CNN + transformer stroke model, a classical XDoG/skeleton/cubic-fit baseline, a hybrid classical-candidate selector, a local upload demo with Desmos plotting, and real-anime fine-tuning/evaluation tooling.

See [`plan.md`](plan.md) for the product plan and [`goal.md`](goal.md) for the detailed technical decisions and measured results.

## Demo

**1. Upload an image** — it is traced into clean line art locally.

![Upload an image and extract line art](imgs/pasted%20file_2.png)

<p align="center">↓</p>

**2. Plot on Desmos** — the predicted cubic Bézier curves are emitted as parametric expressions and drawn on the graph.

![Cubic Bézier curves plotted on Desmos](imgs/pasted%20file.png)

Run the local demo with `.venv/bin/dcomp demo` and open <http://127.0.0.1:8766>.

## Pipeline

```text
inference:  image -> XDoG line map -> 64x64 patches -> model -> merge/join -> stroke JSON -> Desmos
training:   patch -> model -> 10 cubic Bézier queries -> Hungarian + L1 + BCE loss
```

- **Stroke format** (`src/dcomp/ir/strokes.py`): each stroke is one cubic Bézier with 4 control points, full-image pixel coordinates, y-down. The emitter flips y and writes Desmos `((1-t)^3 x0 + ... , ...)` parametric equations.
- **Patches**: 64×64 px, 8 px overlap, stride 56 px, 10 stroke queries per patch (8 coordinates + 1 existence logit).
- **Model** (`src/dcomp/ml/models/stroke_model.py`): small stride-4 CNN encoder + 6-layer transformer decoder (~7M parameters for v2), trained locally on an RTX 3050.
- **Merging** (`src/dcomp/ml/merge.py`): deduplicates overlap seams, drops tiny strokes, greedily joins fragments by endpoint gap and tangent agreement, refits to cubics, and caps at a curve budget.
- **Line extraction** (`src/dcomp/trace/xdog.py`): XDoG threshold (0.35), small-component removal, skeletonization.
- **Classical baseline** (`src/dcomp/fit/classical.py`, `fit/cubic.py`): skeleton tracing + recursive fixed-endpoint cubic fitting. Currently the strongest visual baseline.
- **Post-prediction refinement** (`src/dcomp/ml/refine.py`): training-free optimization of predicted cubics against the blurred XDoG line map using a batched local-window differentiable rasterizer (`render_stroke_windows` in `render/diffrender.py`).
- **Hybrid selector** (`src/dcomp/ml/hybrid.py`): classical candidates ranked by greedy coverage of target ink (prefix-optimal curve caps), as a training-free baseline for learned candidate scoring.

## Status

| Stage | State |
|---|---|
| Phase 0–1: stroke JSON, rasterizer, metrics, Desmos emitter, curve-budget benchmark | Done |
| Phase 2: synthetic patch data, model, local-GPU training chain | Done |
| Phase 3: end-to-end tiled inference, merge/join, local demo | Done |
| Phase 4: show-disjoint anime split, classical baseline, real fine-tuning, evaluation, refinement | In progress |
| Phase 5: docs/report with failure cases | In progress |

Selected validation/test numbers (see `goal.md` and `logs/` for full details):

| Method | Split (cap 100) | F1@2px | Chamfer (px) | Strokes |
|---|---|---:|---:|---:|
| `anime_v2` model | val | 0.600 | 2.43 | ~88 |
| `anime_v2` + refinement | val | 0.675 | 2.10 | ~79 |
| Classical baseline | val | 0.790 | 1.63 | ~100 |
| Classical baseline | frozen test (cap 200) | 0.909 | 0.80 | 176.7 |
| `anime_v2` model | frozen test (cap 200) | 0.601 | 2.37 | 93.2 |

The frozen test set is untouched by tuning; improvements are validated on the 150-image validation split first.

## Installation

Requires Python 3.11+.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
# optional model/ML extras
.venv/bin/pip install -e ".[ml]"
```

Copy `.env.example` to `.env` and set `DESMOS_API_KEY` to enable **Plot in Desmos** in the demo. Never commit `.env`.

Run the checks:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/lint-imports
```

## Quick start

### Local upload demo

```bash
.venv/bin/dcomp demo --port 8766 --device cpu
```

Open <http://127.0.0.1:8766>. Upload an image or pick a sample, choose the curve method (`model`, `classical`, or `hybrid` via the API; the UI defaults to `hybrid`) and detail preset (`standard`, `detailed`, `ultra`), then inspect the original, line map, and predicted curves, download PNG/stroke JSON, or click **Plot in Desmos**.

Use a specific checkpoint:

```bash
.venv/bin/dcomp demo --checkpoint checkpoints/real/anime_v2/model.pt --device cuda
```

### Classical baseline from the CLI

```bash
.venv/bin/dcomp classical assets/samples/lineart.png \
  -o out/classical/lineart.json --tolerance 1.5 --max-strokes 200
```

### Score strokes against a target line image

```bash
.venv/bin/dcomp score-strokes assets/samples/hand_strokes.json \
  --target assets/samples/hand_strokes_target.png
```

### Plot hand-written strokes / generate a viewer

```bash
.venv/bin/dcomp plot-strokes assets/samples/hand_strokes.json -o out/stroke-demo
```

### Other CLI commands

```bash
.venv/bin/dcomp --help
.venv/bin/dcomp validate FILE.json     # validate IR v1.0 document
.venv/bin/dcomp run IMAGE -o out/run   # full color-fill pipeline (fallback)
.venv/bin/dcomp ui -o out              # local studio dashboard
.venv/bin/dcomp eval ...               # pixel/line metrics
.venv/bin/dcomp sweep ...              # parameter sweeps
.venv/bin/dcomp report ...             # generate reports
```

## Training and evaluation

Synthetic patch training (deterministic, seeded):

```bash
.venv/bin/python scripts/train_synthetic.py --train-patches 5000 --val-patches 128 \
  --milestone 1 --steps 250 --batch-size 32 --lr 1e-3 \
  --out checkpoints/synthetic/milestone1
```

Real anime dataset preparation (reads show folders from `data/anime_images`, writes gitignored `data/real_patches/anime_v1/`):

```bash
.venv/bin/python scripts/prepare_anime_dataset.py --workers 6
```

Real-patch fine-tuning:

```bash
.venv/bin/python scripts/train_synthetic.py --dataset real \
  --data-dir data/real_patches/anime_v1 \
  --init-from checkpoints/synthetic/scaled/model.pt \
  --out checkpoints/real/anime_v1 --steps 600 --batch-size 32 --lr 2e-4 \
  --eval-every 100
```

Frozen-test evaluation and validation diagnostics:

```bash
.venv/bin/python scripts/evaluate_anime.py --split test \
  --model anime_v2=checkpoints/real/anime_v2/model.pt --max-strokes 200
.venv/bin/python scripts/diagnose_anime.py --refine
```

## Project layout

```text
src/dcomp/
  cli.py             Typer CLI wiring
  pipeline.py        full color-fill pipeline (fallback)
  ir/                IR models, stroke JSON (`strokes.py`), transforms
  trace/             preprocessing/tracing: XDoG, contours, potrace
  fit/               classical skeleton tracing and cubic Bézier fitting
  ml/                stroke model, losses, patch data, inference, merge, refine, hybrid
  render/            differentiable rasterizer, Desmos API client, self-render
  emit/              stroke → LaTeX/Desmos emitter, viewer generation
  evaluate/          metrics, sweeps, experiments, reports
  studio/            local studio server and before/after demo
scripts/             training, dataset prep, evaluation, diagnostics, drawing utilities
web/demo/            static assets for the upload demo
web/studio/          static assets for the studio dashboard
schema/              IR JSON schema
tests/               pytest unit, integration, and golden tests
assets/samples/      smoke-test images and sample stroke JSON
logs/                dated lab logs (commands, results, limitations)
```

## Important notes

- `.env`, `checkpoints/`, `out/`, `data/`, generated `viewer.html`, and dataset artifacts are gitignored. Never commit the Desmos API key or generated viewers that contain it.
- The frozen test set (`data/eval/`, `data/real_patches/anime_v1/test_hashes.sha256`) is for final evaluation only; do not tune on it.
- `assets/samples/` and `data/anime_images/` are for smoke testing and local training data respectively; see `goal.md` for licensing/curation rules.
- The best learned checkpoint as of the current logs is `checkpoints/real/anime_v2/model.pt` (checkpoints are not committed).
- The existing colored-fill pipeline (`dcomp run`, `dcomp ui`) remains as a fallback and is not part of the line-art v1 scope.
