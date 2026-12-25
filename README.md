# dcomp

**Anime image → monochrome Desmos line art**, with a learned image-to-stroke model in progress.

The new direction is an ML-heavy compiler:

```
anime image → preprocess → neural network predicts Bézier strokes → deterministic Desmos emitter
                                        ↑                                      │
                                        └──── differentiable render loss ◄─────┘
```

The model predicts **curve geometry** (sets of cubic Bézier strokes), and the
emitter converts that geometry into valid Desmos LaTeX. The existing colored
fill pipeline is retained as the classic baseline, teacher/pseudo-label source,
and fallback.

See [docs/GOAL.md](docs/GOAL.md) for the full goal, revised milestones
(M4.0–M6), evaluation plan, and local-vs-Colab compute split.

## Status

- **M0–M3 complete:** deterministic fill pipeline, PL/C emitters, curve
  fitting/merge, self-render + Desmos proxy validation (E2 `r = 0.99247`),
  sweeps, metrics, reports, studio UI.
- **Pivot:** line-art neural stroke predictor is the new primary target.
- **M4.0 done:** classic monochrome line mode (`output_mode=line` default),
  stroke-only emitter, open-stroke IR, line self-render, line metrics.
- **Next:** M4.1 differentiable renderer + synthetic dataset, then neural
  training.

## Quickstart

```bash
# run the legacy fill baseline on an image
.venv/bin/dcomp run assets/samples/graphic.png -o out/demo

# inspect runs in the local studio UI
.venv/bin/dcomp ui -o out --port 8765

# tests
.venv/bin/pytest -q
```

Training is planned for Google Colab (GPU), while preprocessing, synthetic data
generation, evaluation, inference, and tests run locally. Checkpoints and
datasets stay untracked.
