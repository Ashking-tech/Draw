# Plan: image to Desmos with a trained model

## Goal
Upload an anime image and see it plotted as black line art on a Desmos graph, using curves predicted by a model you trained.

**Research question:** can the model reach the same visual error as classical curve fitting with fewer strokes?

## Scope for v1
- **In:** black lines, fixed stroke width, still images
- **Out:** color, shading, variable width, video
- **Existing colored fill pipeline:** kept as a fallback

## Architecture
```
inference:  image -> line map -> patches -> model -> merge -> Desmos graph
training:   patch -> model -> control points -> loss
```
Desmos plotting is not part of training.

## Fixed formats
- Stroke: 4 control points `(x, y)` in `[0, 1]`, relative to the patch
- Patch: 64x64, 8 px overlap, at most 10 strokes (check against real patches)
- Model output: 10 x (8 coordinates + 1 existence logit)
- Full image: JSON list of strokes in image coordinates

## Model
Small CNN encoder + transformer decoder with 10 stroke queries, about 2-5M parameters, trained from scratch. A pretrained ResNet-18 encoder is an experiment for later.

## Phase 0: foundations
- [ ] Define the stroke JSON format
- [ ] Differentiable Bezier rasterizer in PyTorch
- [ ] Chamfer distance, precision/recall at 1-2 px

**Done when:** you can render strokes and score them against a target.

## Phase 1: plot on Desmos
- [ ] Emitter: `((1-t)^3 x0 + 3(1-t)^2 t x1 + 3(1-t) t^2 x2 + t^3 x3, ...)` for `0 <= t <= 1`, with y flipped
- [ ] Web page that loads the Desmos API with your API key
- [ ] Plot each stroke with `calculator.setExpressions`
- [ ] Find how many curves it handles before it lags

**Done when:** a hand-written stroke JSON appears on the graph.

## Phase 2: train on synthetic data
- [ ] Generator for random curves, junctions, short marks and empty patches
- [ ] Loss: Hungarian matching, L1 on control points (either point order), BCE on existence
- [ ] Milestones: 1 stroke, then 3, then 10
- [ ] Overfit 100 patches before scaling up

**Done when:** predictions on unseen synthetic patches look right.

## Phase 3: end to end on real images
- [ ] Line extraction (XDoG or Anime2Sketch)
- [ ] Split into patches, run the model
- [ ] Merge strokes across seams, remove duplicates
- [ ] Upload an image and plot the result

**Done when:** a real image appears on Desmos. Expect it to be rough.

## Phase 4: improve and compare
- [ ] Freeze 100 test images, never used in training
- [ ] Build the baseline: threshold, skeletonize, fit cubic Beziers
- [ ] Fine-tune on allowed real art (your own, CC0, openly licensed) with render, matching and stroke count losses
- [ ] Make synthetic data resemble the real failures
- [ ] Plot error vs. stroke count, model against baseline

**Done when:** you can answer the research question.

## Phase 5: ship
- [ ] Clean demo, README, short report with failure cases

## Risks
| Risk | Response |
|---|---|
| Model fails on real lines | Vary width, noise and gaps in synthetic data |
| Model predicts no strokes | Weight the existence loss, balance empty patches |
| Render loss stalls | Soften stroke edges at first, keep matching loss |
| Seams look broken | Match endpoints by distance and tangent angle |
| Model loses to baseline | Report why; the trained model is still the project |

## Reading
- DiffVG (Li et al., 2020)
- Deep Vectorization of Technical Drawings (Egiazarian et al., 2020)
- General Virtual Sketching Framework for Vector Line Art (Mo et al., 2021)
- DETR (Carion et al., 2020)

## Start here
1. Stroke JSON format
2. Plot one hand-written curve on Desmos
3. Rasterizer, then the one-stroke model
