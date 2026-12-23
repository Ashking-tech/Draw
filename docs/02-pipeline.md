# 02 — Pipeline specification

Stage by stage. Each section states: **purpose, input, output, parameters,
algorithm, failure modes, acceptance test.**

---

## Stage 0 — Preprocess

**Purpose.** Normalize the input so downstream cost is bounded and color
distances are perceptually meaningful.

**Input** `PIL.Image` (any mode, any size).
**Output** RGB `PIL.Image`, longest side ≤ `max_side` (default 640).

**Steps**

1. Convert to RGB (drop alpha; composite over white — Desmos has no
   transparency in the base canvas, and treating alpha as a layer is a v2
   feature).
2. Resize with Lanczos if `longest_side > max_side`. Downscale only; never
   upscale (upscaling invents detail that costs expressions).
3. Optional bilateral/`cv2.pyrMeanShiftFiltering` denoise — this materially
   reduces spurious regions in noisy photos. Parameter: `denoise` bool.

**Why 640.** The number of distinct contours scales with resolution, and
contour count scales expression count. 640 is the largest size where the
polygon tier stays under a few hundred regions on typical photos. This is
measured in E2, not assumed.

**Failure modes**
- Very wide aspect ratios → cap on longest side keeps the shorter side tiny;
  acceptable.
- 1-bit line art → upscaling would help fidelity but costs nothing in
  expressions for line art; special-case later if needed.

**Acceptance** `dcomp stage preprocess img.png` writes `out/00-pre.png` with
correct dimensions and no alpha.

---

## Stage 1 — Quantize

**Purpose.** Convert a continuous color field into `k` flat layers. This is the
single most important stage for both fidelity and expression count: **k is
literally the number of filled regions**, i.e. the floor on expression count.

**Input** RGB image.
**Output** `labels` (H×W `uint8`, value = palette index) + `palette` (list of
sRGB hex, sorted).

**Algorithm**

1. Convert sRGB → CIELAB (`skimage.color.rgb2lab`). Lab is approximately
   perceptually uniform, so Euclidean distance in Lab ≈ ΔE76. Doing k-means in
   RGB is a known mistake — it wastes clusters on dark colors where the eye
   can't distinguish them.
2. **k-means** on a subsample (≤ 50k pixels, deterministic stride sampling) to
   find centroids fast, then assign all pixels by nearest centroid in Lab.
   - `cv2.kmeans` with `KMEANS_PP_CENTERS`, `attempts=3`, `seed=0`, or
     `sklearn.cluster.MiniBatchKMeans` if cv2 is unavailable.
3. **Refine assignment** with a spatial smoothness term: one pass of
   majority-vote over a 3×3 window on the label image, but *only* for pixels
   whose Lab distance to their second-nearest centroid is small (< `merge_delta`).
   This kills salt-and-pepper regions that would each become a contour.
4. **Merge near-duplicate centroids** (ΔE < 2.5) and re-index. Prevents paying
   for two layers the eye cannot tell apart.
5. **Drop tiny layers**: any cluster with area < `min_area_frac` (default
   0.2%) of the image is reassigned to its neighboring layer. Prevents 60
   speckle regions each costing an expression.
6. Sort palette by ascending luminance so the emitter draws background first.

**Parameters** `colors` (k, default 12), `min_area_frac`, `merge_delta`,
`seed`.

**Notes**
- `k` should be chosen by sweep, not guessed. E3 measures SSIM vs k; expect
  diminishing returns after 10–14 for photos and 4–6 for logos.
- Anti-aliased edges get assigned to whichever side is closer, producing a
  1px staircase. That is fine — the trace stage smooths it, and the fit stage
  removes the staircase entirely.

**Failure modes**
- Gradients (skies, skin) → banding. Mitigation: more colors, or accept it;
  document as a known limitation.
- Very small images (k > number of distinct colors) → empty clusters. Handle by
  reducing k to the number of occupied clusters.

**Acceptance** `out/01-labels.png` visualized with the palette looks like a
posterized version of the input; no cluster has < 0.2% area.

---

## Stage 2 — Trace

**Purpose.** Turn each label mask into closed contours, and each contour into
either a polygon (tier 0) or a set of cubic Béziers (tiers 1–2).

**Input** `labels`, `palette`.
**Output** `List[Region]`, each with `color`, `area`, `rings: List[Ring]`,
`bbox`, and `representation` (polygon | cubics).

**Algorithm — two backends behind one interface**

### Backend A: Potrace (default)

For each label index `i`:

1. Build a binary mask (`labels == i`).
2. Write to a temp PBM/PGM and invoke `potrace -b svg -t <turdsize> -a <alphamax>
   -O <opttolerance>` (subprocess) **or** `pypotrace` bindings if installed.
3. Parse the SVG path (`M ... C ... z`). Potrace emits only `M`, `C`, `L`, `z`
   — a trivial parser, no general SVG library needed.
4. **Bézier bridging**: Potrace emits one path per connected component and per
   hole, but SVG path data cannot express "this ring is a hole in that ring."
   We recover containment by point-in-polygon testing of ring centroids and
   store it as `Ring.parent_id`. Desmos cannot render holes natively (see
   [03](03-desmos-constraints.md)), so this is used by the emitter's keyhole
   cutter, not by Desmos directly.

Potrace parameters map directly onto our error knob:

| Potrace | Meaning | Our knob |
|---|---|---|
| `-t, --turdsize` | discard speckles ≤ n px | `min_area` |
| `-a, --alphamax` | corner threshold (0 = all corners, 1.334 = all smooth) | `corner` |
| `-O, --opttolerance` | curve optimization tolerance | **ε** |
| `-u, --unit` | quantization of coordinates | `precision` |

`-O` is the fidelity knob. This is the parameter that produces the whole
Pareto curve in tier 1/2. Tier 0 uses `-a 1.334 -O 0` (polygon-friendly, all
smooth) because tier 0 is going to resample to a polyline anyway.

### Backend B: raw contours + Schneider (control path)

1. `cv2.findContours(mask, RETR_CCOMP, CHAIN_APPROX_NONE)` → point sequences.
2. Light smoothing: Chaikin or a Gaussian on the contour points (Potrace
   doesn't need this; raw contours do, because pixel staircases create
   high-frequency tangent noise that breaks Schneider's tangent estimator).
3. Corner detection (Rosin–Freeman or curvature threshold) → split the contour
   at corners into smooth runs.
4. Schneider `FitCurve(points, error)` per run → cubics.
5. Merge collinear/near-degenerate segments; drop cubics whose flatness is
   below `precision`.

Backend B exists because it gives direct control over per-segment ε (needed
for the saliency budget in M5) and because it is the honest way to verify the
claim "Potrace + Schneider is redundant" rather than just asserting it.

**Selection** `trace.backend = potrace | contour`. Default `potrace`.

**Failure modes**
- Potrace binary missing → fall back to contour backend with a warning.
- Mask touches image border → contour is clipped; Potrace handles this
  correctly, `findContours` does not. Pad the mask by 1px, trace, then clip.
- Single-pixel regions → `turdsize` filters them.
- Ring/hole topology → recorded in IR, unresolved until emit.

**Acceptance** Reconstructing polygons from `out/02-regions.json` and
rasterizing gives an image within 2% pixel error of `out/01-labels.png`.

---

## Stage 3 — Fit

**Purpose.** Reduce control point count while staying within ε of the traced
geometry. In practice this is *mostly* a no-op for backend A, which is the
point of [ADR-001](10-decisions.md#adr-001-potrace-vs-schneider).

**Input** `List[Region]`.
**Output** `List[Region]` with simplified `rings`.

**Algorithm**

1. **Tier 0 (polygon)**: resample each ring to a target vertex count
   `V_per_region` by arc-length parameterization, then run Douglas–Peucker at
   tolerance ε. Keep the first vertex and closing edge.
2. **Tier 1/2 (cubic)**: for backend A output, apply a *segment merge* pass:
   walk consecutive cubics and merge pairs whose merged fit error < ε (this is
   Schneider's core operation applied at the segment level, not the point
   level). For backend B output, Schneider already produced the minimal
   segment set — skip.
3. **Degenerate cleanup**: drop cubics shorter than `0.25 px`; collapse
   cubics whose control polygon is flat into lines.
4. **Reindex** deterministically: sort regions by `(area desc, bbox.y, bbox.x)`,
   rings by `(area desc)`, cubics by traversal order.

**Parameters** `epsilon` (ε, in pixels, default 1.0), `V_per_region`
(default 48 for tier 0).

**The ε knob, quantified.** For a 640px image, ε = 0.5 → near-exact outlines,
many segments; ε = 4 → visibly angular, few segments. Expect roughly
`segments ∝ 1/√ε` for smooth contours. This curve is measured in E4.

**Failure modes**
- ε too large → contours self-intersect. Detect via segment-segment
  intersection test and reject the merge (fall back to previous ε).
- ε too small → control points at sub-pixel precision produce ugly LaTeX and
  no visible benefit. Floor ε at `0.3`.

**Acceptance** Segment count is monotonically non-increasing as ε increases
(assert this in a unit test — it's a cheap invariant that catches real bugs).

---

## Stage 4 — Assemble IR

**Purpose.** Produce the single document that every emitter and the evaluator
consume.

**Input** `List[Region]` + `RunConfig`.
**Output** `Document` (see [04-ir-and-contracts.md](04-ir-and-contracts.md)),
serialized to `out/04-graph.json`.

**Steps**
1. Assign each region a stable `id` (`r0001`…).
2. Compute `bbox` and `area` in **graph coordinates** (see below).
3. Attach `color` as both sRGB hex and Lab (Lab is needed by the evaluator to
   weight error perceptually).
4. Attach `saliency` score (default 1.0 until M5).
5. Embed `RunConfig` + code version + source image hash in `metadata`.
6. **Coordinate transform**: image pixel space (y down) → Desmos graph space
   (y up), origin at image center, 1 graph unit = 1 pixel, then scale so the
   graph is ~10 units tall. Store the transform in metadata so the evaluator
   can invert it.

**Acceptance** `out/04-graph.json` validates against the JSON schema; total
area of regions ≈ image area within 1%.

---

## Stage 5 — Emit

**Purpose.** IR → something Desmos will actually accept.

Detailed in [05-emitters.md](05-emitters.md). Three tiers, two output formats
(`.txt` and API `.json`), plus a viewer.

**Acceptance** `viewer.html` opened locally with a valid API key renders a
graph whose silhouette matches `out/render-self.png`.

---

## Stage 6 — Evaluate

**Purpose.** Score the output honestly.

Detailed in [06-evaluation.md](06-evaluation.md).

**Acceptance** `dcomp eval --image out/render-desmos.png --reference img.png`
emits `report.json` with SSIM, expression count, vertex count, and render time.
