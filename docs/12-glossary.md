# 12 — Glossary

**α (alphamax)** — Potrace's corner-detection threshold. 0 = treat every
vertex as a corner (polygonal); 1.334 = treat everything as smooth (all
curves).

**Bézier, cubic** — a curve defined by 4 points (2 endpoints + 2 control
points). The unit of output in tiers PL and C.

**Bernstein form / power basis** — two ways to write a cubic. Bernstein is
`(1-t)³P₀ + 3(1-t)²tP₁ + 3(1-t)t²P₂ + t³P₃`; the power basis is
`at³+bt²+ct+d`. Same curve; the power basis is shorter to write and cheaper to
evaluate, so we emit it (ADR-010).

**Boundary IoU** — IoU between two edge maps after dilating both. Measures
whether outlines land in the right place; SSIM barely notices a 1 px offset.

**Cell (sweep)** — one `(image, config)` combination in a sweep grid. Identified
by a content hash so the sweep is resumable.

**ΔE (Delta E)** — perceptual color difference in Lab space. ΔE76 is plain
Euclidean distance; ΔE2000 is the better-corrected version used for reporting.

**DiffVG** — "Differentiable Vector Graphics," a rasterizer that lets you
backpropagate through vector shapes to their control points. Used for M4.

**Douglas–Peucker** — polyline simplification: drop points that lie within ε of
the line between their neighbours. Used for tier P resampling.

**ε (epsilon)** — the fidelity knob. Maximum allowed deviation between the
traced contour and the fitted curve, in pixels. Larger ε → fewer segments →
lower fidelity. Defaults are set by experiment E4, not by taste.

**Expression** — one entry in a Desmos graph (one row in the sidebar). The
primary cost unit, and the x-axis of the main figure.

**Fill** — a colored region rather than a stroke. In Desmos, a `polygon`
expression provides both fill and stroke at once (ADR-005).

**Graph coordinates** — Desmos units: y-up, origin at the image centre, 1 unit
≈ 64 px at our default scale. The IR is always in graph coordinates.

**IR (intermediate representation)** — the JSON document in
[04](04-ir-and-contracts.md). The contract between stages.

**Keyhole cut** — a zero-width slit joining an outer ring to an inner ring so
the two become one polygon, faking a hole. Deferred (ADR-009).

**k (colors)** — the number of quantized layers, which equals the number of
filled regions, which is the floor on expression count in tier P.

**k-means** — clustering used for color quantization. Run in Lab space
(ADR-002).

**Lab (CIELAB)** — perceptually uniform color space. Distance in Lab ≈
perceived difference.

**Layer** — one quantized color and all the regions that carry it. Roughly
synonymous with "expression" in tier P.

**List broadcasting** — Desmos evaluating an expression elementwise over a
list, producing multiple curves/points from one expression. The mechanism that
*might* collapse tier C to O(1) expressions (E1).

**Paint-over** — drawing a hole as its own opaque layer on top of its parent,
instead of cutting a hole. Our default hole strategy (ADR-009).

**Pareto curve / surface** — the set of best achievable fidelity at each cost.
Three-dimensional here: expressions, vertices, SSIM (ADR-003).

**Polygon tier (P)** — one filled `polygon` per layer. Cheapest, default.

**Potrace** — the classic bitmap→vector tracer. Already fits Béziers, which is
why we don't re-fit them (ADR-001).

**Power basis** — see Bernstein form.

**Region** — one connected area of one color, with an outer ring and zero or
more hole rings. Several regions make up a layer.

**Ring** — one closed contour. `role: outer` or `role: hole`, with a `parent`
link for nesting.

**Saliency** — a per-region importance weight used to allocate error budget
non-uniformly (M5).

**Schneider's algorithm** — the Graphics Gems `FitCurve` routine: fits cubic
Béziers to a point sequence under an error tolerance, using tangent estimation,
Newton–Raphson reparameterization, and recursive splitting at the worst point.

**Seam** — the hairline gap between adjacent filled polygons caused by
antialiasing. Measured as seam ΔE; mitigated by a bleed pass.

**Self-render** — rasterizing our own IR. Fast, but only a proxy for Desmos
(ADR-004).

**Shared vertex pool** — storing each ring's vertices once and referencing them
by index from segments, so joints are exact by construction (ADR-006).

**SSIM** — structural similarity, the headline fidelity metric. 1.0 = identical.

**Tier** — the output strategy: P (polygon), PL (polygon + selected curves), C
(all curves). See [05](05-emitters.md).

**Turdsize** — Potrace's speckle filter: discard components smaller than n px.
Maps to our `min_area`.

**Vertices** — total point count across all emitted geometry. The hidden cost
axis, distinct from expression count.
