# dcomp — New Goal and Milestones

## New goal

Turn anime images into **clean monochrome Desmos line art** using a learned
image-to-stroke model.

```
anime image
  → preprocess / line-art target
  → neural network predicts a set of Bézier strokes
  → deterministic Desmos emitter
  → differentiable renderer
  → image/stroke loss
  → train model + optional per-image refinement
```

The model predicts **geometry**, not raw LaTeX:

- a variable-size set of open/closed strokes
- each stroke is cubic Bézier control points `(p0, c1, c2, p3)`
- stroke-only, monochrome by default
- existing emitter converts geometry to Desmos LaTeX expressions

The deterministic fill pipeline already built (quantize → trace → fit → emit)
is kept as:

- classic line-art baseline after adding stroke-only line mode
- teacher / pseudo-label generator
- fallback when the neural model is unavailable or exceeds budgets

### Non-goals

- Predicting raw Desmos equation strings with an LLM
- Making full-color reconstruction the primary product
- Training a giant model from scratch on copyrighted data

## Existing foundation (completed)

M0–M3 built and validated:

- image preprocess, Lab k-means, Potrace tracing, cubic fitting and merge
- IR model and validation, polygon/PL/C emitters, viewer, graph.txt
- self-render proxy and Desmos API renderer (E2 Pearson `r = 0.99247`)
- metrics, resumable sweep harness, report generation, hard caps
- studio UI for inspecting runs

These remain as legacy fill-baseline code and as reusable infrastructure.

## Revised milestones

### M4.0 — Line-art foundation (deterministic baseline) — IMPLEMENTED

Implemented: `output_mode=line|fill` (line default), Canny/Otsu line mask,
stroke-only emitter (`tier=line`), open-stroke IR support, line self-render,
line metrics (`--mode line`), and `dcomp run --output-mode line`.

Goal: make a usable monochrome line-art compiler before any neural training.

- Add `output_mode = fill | line` (default for the new product: `line`).
- Add line extraction: grayscale / dark-mask / edge extraction → binary line mask.
- Extend IR to represent open strokes cleanly (reuse ring/segments or add a
  stroke primitive), with stroke width/opacity metadata.
- Add stroke-only emitter: no fill polygons; only line/cubic expressions.
- Update self-renderer for open strokes and stroke-only IR.
- Add line-art metrics: stroke precision/recall/F1, dilated edge IoU,
  Chamfer distance, edge/grayscale SSIM, expression/stroke count.
- Add classic line mode to `run_pipeline` and CLI; keep fill mode as legacy.
- Re-check hard caps for stroke-only graphs.

**Gate:** classic line mode runs on anime test frames offline, emits valid
Desmos LaTeX, self-renders recognizable outlines, and passes budget caps.

### M4.1 — Differentiable renderer + synthetic dataset

- Add `render/diffrender.py`: pure-PyTorch differentiable stroke rasterizer
  (anti-aliased thin lines; differentiable through control points).
- Add synthetic anime-like line generator (`src/dcomp/ml/data/synthetic.py`):
  random strokes, curves, closed shapes, simple faces/hair-like contours;
  render to images with known target curves.
- Add dataset/tensor utilities and fixed deterministic splits.
- Verify finite gradients and overlap between differentiable and self renders.
- Establish `classic_line` baseline metrics on the synthetic + anime sets.

**Gate:** renderer gradients pass numerical checks; synthetic dataset
reproduces fixed samples from seed; baseline metrics logged reproducibly.

### M4.2 — Neural stroke predictor (supervised)

- Add encoder (CNN / small ViT) + transformer or DETR-style set decoder.
- Predict up to `max_strokes` strokes: existence flag + cubic control points.
- Add Hungarian matching loss, control-point/geometry loss, existence loss,
  render loss, and budget penalty.
- Add training CLI (`dcomp train`) with config, checkpoints, metrics, resume.
- Add inference integrated into `run_pipeline` (`vectorizer = neural`), with
  deterministic line fallback.
- Validate/normalize predicted curves and prune to caps.

**Gate:** neural model trained on synthetic data beats or approaches classic
line baseline on held-out synthetic images, and inference runs end-to-end to
Desmos expressions.

### M4.3 — Anime pseudo-labels + render-loss fine-tuning

- Generate pseudo-label stroke sets from the classic line pipeline on unlabeled
  anime frames; filter by quality/size.
- Train/adapt the predictor on synthetic → anime pseudo-labels.
- Fine-tune with differentiable render loss against line/edge targets.
- Evaluate on held-out anime frames with line metrics and budget caps.

**Gate:** documented comparison of classic line vs neural vs neural+finetune at
equal expression budget; keep whichever wins, or document negative result.

### M4.4 — Test-time curve refinement

- Per-image optimization of predicted control points with differentiable
  render loss (DiffVG-style or pure-PyTorch fallback).
- Shared-vertex parameterization, simplicity/self-intersection rejection,
  segment pruning, CPU-friendly per-region mode.
- Use as optional post-process only if it improves the metric.

**Gate:** refinement improves held-out line metrics at equal or lower
expression count, or is disabled and documented as negative.

### M5 — Learned saliency / budget allocation

- Score strokes/regions by visual importance (face/eyes/edges/contrast).
- Prune/allocate strokes under expression and vertex caps.
- E8 ablation: classic line baseline vs neural predictor vs neural +
  refinement vs saliency budget.
- Keep heuristic saliency as fallback; add face detection only if it earns its
  cost.

**Gate:** ≥ +0.005 edge-F1 (or agreed primary line metric) at equal budget, or
documented negative result.

### M6 — Polish and reproduction

- Code-generated report with per-image qualitative comparisons and Pareto
  plots for line art.
- Clean quickstart, CLI docs, tests, CI, checkpoint/dataset instructions.
- One-command reproduction for evaluation and training smoke test.
- Real Desmos spot checks for line-art graphs.

## Compute plan: local vs Google Colab

Use **both**, split by task:

### Local (CPU, works offline)

- all preprocessing, line extraction, classic line baseline
- synthetic dataset generation and storage
- evaluation, metrics, report generation, Desmos spot checks
- unit tests and small smoke training runs
- model inference for individual images once a checkpoint exists

### Google Colab (GPU training)

- actual model training and hyperparameter sweeps
- fine-tuning on anime pseudo-label dataset
- test-time refinement experiments if local GPU is unavailable

Practical Colab rules:

- Mount Drive or upload a generated dataset archive; save checkpoints to Drive
  because Colab runtimes are ephemeral and time out.
- Keep dataset generation deterministic and versioned locally; share the same
  config/seed on Colab.
- Start with a small model/image resolution so a run fits a free T4 session.
- Download only the best checkpoint (e.g. `model.pt`) into a gitignored local
  directory (`checkpoints/`); never commit datasets or checkpoints.
- Keep PyTorch CPU fallback for local inference/tests; Colab is for training,
  not required for the product to run.

## Repository changes planned

New/updated modules:

- `src/dcomp/ml/` — data, models, losses, training, inference
- `src/dcomp/render/diffrender.py` — differentiable stroke renderer
- `src/dcomp/emit/tier_line.py` — stroke-only emitter
- `src/dcomp/evaluate/line_metrics.py` — line-art metrics
- `src/dcomp/config.py` — `output_mode`, `vectorizer`, model/line fields
- `src/dcomp/pipeline.py` — legacy fill / classic line / neural line dispatch
- `tests/` — line IR/emitter/renderer/model/gradient tests

Kept as legacy baseline/teacher: quantize, trace, fill emitters, existing
metrics/report/studio UI.
