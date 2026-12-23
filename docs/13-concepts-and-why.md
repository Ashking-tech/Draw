# 13 — Concepts and why we use them

A learning companion to the spec. For each technique: **what it is**, **why it
earns its place here specifically**, **where it lives in the pipeline**, and
**the gotcha that bites people**.

Read it in order, or jump to whatever the current stage touches. Every entry
names the experiment that validates it, so the doc doubles as a reading list
tied to the work.

---

# Part A — The framing

## A1. Raster vs vector

**What.** A raster image is a grid of colored pixels. A vector image is a set
of mathematical shapes — curves with control points — that get rasterized at
display time. Same picture, two completely different data structures.

**Why it matters here.** Desmos has no pixel buffer. It has expressions, and
expressions describe *shapes*. So this project is not "draw an image in
Desmos", it's "convert a raster to a vector representation, then express that
vector representation in Desmos's particular dialect." Once you see it that
way, the whole pipeline is just a standard vectorization pipeline with an
unusual output format.

**In this project.** Everything before `emit` is vectorization. `emit` is
translation.

**Gotcha.** People expect vectorization to be lossless. It never is — you're
choosing which information to throw away, and the interesting engineering is
choosing *which*.

## A2. This is a compression problem with a weird cost function

**What.** Any image→smaller-representation mapping is lossy compression. The
question is always what you're allowed to spend.

**Why it matters here.** In JPEG you spend bits. Here you spend **expressions**
and **vertices**, and the exchange rate between them is undocumented. That
makes this a compression problem where the cost function is partly unknown and
has to be *measured* (E1, E6). That's the unusual, interesting part.

**In this project.** The 3D cost model in [ADR-003](10-decisions.md#adr-003-three-dimensional-cost-model).

**Gotcha.** Optimizing a proxy you can measure (expression count) while
ignoring the one you can't (frame time) is the classic failure. It's why
`pan_latency_ms` is in the sweep row schema.

---

# Part B — Color

## B1. Why CIELAB and not RGB

**What.** sRGB is a gamma-encoded, device-oriented space. CIELAB is designed so
that **Euclidean distance approximates perceived difference**. `L*` is
lightness, `a*` is green–red, `b*` is blue–yellow.

**Why it matters here.** k-means minimizes squared Euclidean distance. Run it
in sRGB and you are literally optimizing "distance in a space that doesn't
match human vision." Concretely: sRGB distance 20 between two dark blues is a
much bigger perceptual jump than sRGB distance 20 between two bright yellows,
because sRGB's gamma curve compresses the highlights. So sRGB k-means
over-spends clusters on bright regions and under-spends on shadows.

**In this project.** `quantize/lab.py`, [ADR-002](10-decisions.md).

**Gotcha.** The conversion path is sRGB → **linear** RGB → XYZ → Lab. Skipping
the linearization step is the single most common bug in hand-rolled Lab code;
`skimage.color.rgb2lab` does it right, use it.

## B2. ΔE — measuring color error in perceptual units

**What.** Delta E is the distance between two colors in Lab. ΔE76 is plain
Euclidean; ΔE2000 applies corrections for how the eye actually behaves in
saturated and dark regions.

**Why it matters here.** It separates two failure modes that SSIM smears
together: **wrong shapes** and **wrong colors**. If your ΔE is high but your
boundary IoU is good, your geometry is fine and your palette is bad — a
completely different bug than the reverse.

**In this project.** Reported metric; assignment uses ΔE76 (cheap), reporting
uses ΔE2000 (accurate).

**Gotcha.** ΔE < 1 is imperceptible, ΔE ~ 2.3 is a "just noticeable difference"
in good viewing conditions. Use those as anchors when reading your own numbers
instead of treating them as abstract scores.

## B3. k-means — and why it's the *structural* decision, not a tuning knob

**What.** Partition N points into k clusters by alternating two steps:
assign each point to its nearest centroid, then move each centroid to the mean
of its points. Repeat until stable. This is Lloyd's algorithm; it minimizes
within-cluster sum of squared distances and converges to a **local** minimum.

**Why it matters here.** This is the reframe that makes the whole project
work. In GIF compression, k is a quality knob. Here, **every cluster becomes a
filled layer, and layer count is the floor on expression count** in the default
tier. So k isn't "how much color detail" — it's "how many shapes am I allowed
to draw." Choosing k = 12 means your graph has at least 12 expressions before
you've drawn a single curve.

**In this project.** `quantize/kmeans.py`, `--colors`, experiment **E3**
(SSIM vs k, find the knee).

**Gotcha — the big one.** k-means assumes clusters are roughly spherical,
similar in size, and convex. Color distributions are none of those. A sky
might be 40% of the pixels; an eye is 0.1%. k-means will happily spend three
clusters on slightly different sky blues and zero on the eye, because it
minimizes *pixel* error and there are a lot of sky pixels. That's why a pure
k-means palette is wrong for us, and why it's followed by:

- a **spatial** cleanup (3×3 majority vote) so a cluster forms contiguous
  regions instead of speckle, and
- a **min-area merge** so clusters that are perceptually distinct but
  spatially tiny get folded into a neighbour.

Those two passes are not polish. They're what makes k-means output *traceable*,
and tracing is what we actually need.

**Also:** always fix the seed. Lloyd's algorithm lands in a different local
minimum each run, and non-reproducible output breaks S5.

## B4. Why k-means and not the alternatives

| Alternative | Why not |
|---|---|
| **Median cut** | Faster, but splits by channel range rather than perceptual error. Worse palettes at equal k, which costs you fidelity for no benefit. |
| **Octree quantization** | Great for GIF, tuned for ≤ 256 colors and bit-depth reduction, not for "give me exactly 12 meaningful layers." |
| **GMM / EM** | Softer cluster boundaries, but we need hard labels (a pixel belongs to exactly one layer), and GMM is slower with no measurable win. |
| **Mean shift** | Spatially coherent by construction — attractive! — but gives a variable, unpredictable number of modes, and k is our budget. |
| **SLIC superpixels** | Tempting and wrong: superpixels are *spatially* coherent but *not* color-coherent, so one color spans dozens of superpixels, and each becomes its own contour. You'd get hundreds of regions for a 12-color image. |

The lesson: the right clustering objective isn't "best color reproduction," it's
"fewest traceable regions at acceptable color error." That's why k-means plus
two cleanup passes beats theoretically nicer clusterers here.

## B5. Banding — the failure mode you can't engineer away

**What.** A gradient quantized to k flat colors becomes visible steps.

**Why it matters here.** Desmos can't do gradients in one expression (you'd
fake it with hundreds of thin polygons, which is a budget disaster). So
gradients — skies, skin, smooth backgrounds — are a hard v1 limitation.

**In this project.** Documented limitation; shows up as high ΔE + low SSIM in
specific regions. Optional dithering before tracing is a cheap experiment
that trades banding for speckle, which the trace stage then has to fight.

**Gotcha.** More k does not fix banding, it just moves the steps closer
together. At some point you're paying expressions for invisible steps. That's
the knee E3 looks for.

---

# Part C — Geometry

## C1. Contours and connected components

**What.** A contour is the boundary of a connected region of same-valued
pixels. `cv2.findContours` traces them as ordered point sequences; it can also
report nesting (which contour is inside which).

**Why it matters here.** A layer (color) usually isn't one blob — it's several
disconnected blobs, and some blobs have holes. "Layer" is a *color*, "region"
is a *connected area*, "ring" is *one closed boundary*. Getting this
vocabulary straight prevents an entire class of bugs where you emit one
polygon per color and wonder why the picture is a solid silhouette.

**In this project.** `trace/contours.py`, `trace/topology.py`, the
layer/region/ring hierarchy in [04](04-ir-and-contracts.md).

**Gotcha.** `findContours` on a mask that touches the image border clips the
contour incorrectly — pad by 1px, trace, then clip. Potrace handles this
properly, which is one reason it's the default backend.

## C2. Polygon simplification — Douglas–Peucker

**What.** Given a point sequence and tolerance ε, recursively keep the point
farthest from the line between the current endpoints if that distance exceeds
ε, and drop everything else. Guarantees no kept point is farther than ε from
the simplified line. Roughly O(n log n) in practice.

**Why it matters here.** Raw pixel contours are 3000-point staircases. ε is the
first place where "fidelity knob" becomes concrete: bigger ε, fewer vertices,
worse silhouette. It's the tier-P equivalent of curve fitting.

**In this project.** `fit/resample.py`, tier P.

**Gotcha.** Douglas–Peucker is greedy, not optimal — the true minimum-vertex
simplification needs O(n³) dynamic programming. We don't care, because (a) it's
a 2× difference in vertex count at best, and (b) for tiers PL/C we replace the
polyline with curves anyway. Knowing *why* the greedy version is fine is more
useful than implementing the optimal one.

## C3. Bézier curves — what a cubic actually is

**What.** A cubic Bézier has 4 points: two endpoints it passes through, and two
control points it's pulled toward but doesn't touch. Evaluated by
`B(t) = (1-t)³P₀ + 3(1-t)²tP₁ + 3(1-t)t²P₂ + t³P₃` for t ∈ [0,1].
Equivalently, de Casteljau's repeated linear interpolation.

**Why it matters here.** This is the only curve primitive Desmos can express in
one parametric expression. Everything in tiers PL/C is a chain of cubics.

Properties that do real work for us:

- **Convex hull property** — the curve stays inside the quad formed by its 4
  control points. Gives cheap bounding boxes and cheap self-intersection
  rejection.
- **Endpoints are interpolated** — so chaining cubics is exact at joints, if
  you share the vertex (that's [ADR-006](10-decisions.md)).
- **C1 continuity is free** — make P₁, the shared endpoint, and the next P₀
  collinear. Potrace does this automatically; a hand-rolled fitter has to be
  told.

**In this project.** `emit/latex.py`, `ir/model.py`.

**Gotcha.** Control points are *not* on the curve. A very common beginner bug
is treating them as waypoints and wondering why the curve bulges away. Also:
cubic, not quadratic or quartic, is the sweet spot — cubics can form an S
(one inflection), quadratics can't without extra segments, quartics add DOF
nobody needs and nothing else supports.

## C4. Curve fitting — Schneider's algorithm

**What.** Given a sequence of points, produce a *minimal* set of cubics that
stay within ε. Schneider's approach (Graphics Gems `FitCurve`):

1. Estimate tangent directions at both ends of the point run.
2. Least-squares fit a single cubic to all the points with those fixed
   endpoints and tangents (solve for the two tangent magnitudes).
3. Find the worst-fitting point. If error ≤ ε, done.
4. Otherwise improve the parameterization (Newton–Raphson on t) and refit.
5. Still too bad? Split at the worst point, estimate a tangent there, recurse
   on both halves.

**Why it matters here.** It's the algorithm that turns "3000 points" into "14
cubics," which is the entire value proposition. ε is the knob, and the
recursion is what makes segment count adaptive: smooth arcs get one big cubic,
corners get several small ones.

**In this project.** `fit/schneider.py`, backend B of the trace stage.

**Gotcha.** The *parameterization* step is what people skip. If you just fit
with uniformly spaced t values you get visibly wrong curves on unevenly sampled
points. Newton–Raphson reparameterization is the part that makes it work, and
it's ~15 lines.

**Important nuance for this project:** if you use Potrace, you **don't need
this**. Potrace already did it. See [ADR-001](10-decisions.md#adr-001-potrace-vs-schneider).
Understanding why is a better lesson than implementing it twice.

## C5. Corner detection — where curves must break

**What.** Find points where the boundary changes direction sharply and force a
segment break there, so the fitter doesn't round off a sharp corner into a
smooth arc.

**Why it matters here.** This is the difference between a logo that looks like
the logo and a logo that looks like a bar of soap. Potrace calls it
`alphamax`: 0 = everything is a corner (polygonal output), 1.334 = nothing is
(all smooth).

**In this project.** `trace` stage; exposed as `--corner`.

**Gotcha.** It's not a binary decision — most real images want
"corners where the corner is sharp, smooth everywhere else," which is exactly
what a curvature threshold with a deadband gives you.

## C6. Topology — holes, winding, and why it's harder than it looks

**What.** A ring is either an outer boundary or a hole inside another ring.
Which is which requires point-in-polygon containment testing and a nesting
tree.

**Why it matters here.** Desmos polygons are a **single closed loop with no
holes**. A letter "O" is one of the most common shapes in the world and Desmos
cannot draw it as one polygon. Two workarounds:

- **Paint-over** — draw the hole as its own opaque layer on top of its parent.
  Two expressions, trivially correct, fails only if the hole isn't opaque.
- **Keyhole cut** — a zero-width slit joining the outer and inner loops so
  they become one loop. One expression, fiddly to get right.

**In this project.** Paint-over ships; keyhole is deferred
([ADR-009](10-decisions.md)).

**Gotcha.** Even-odd vs nonzero winding changes how self-intersecting polygons
fill, and it's browser-dependent enough that the safe move is: never emit a
self-intersecting polygon. Hence the reject-and-revert rule
([ADR-011](10-decisions.md)).

---

# Part D — Why these specific tools

## D1. Potrace, and what it actually does

**What.** Potrace is a bitmap→vector tracer (Selinger, 2003). Its pipeline:

1. **Decompose** the bitmap into closed paths (connected components).
2. **Find the optimal polygon** — dynamic programming that minimizes segment
   count subject to a penalty for deviating from the pixel boundary. This is
   the step that makes Potrace output minimal rather than faithful-but-huge.
3. **Smooth** the polygon into Béziers — corner detection (`alphamax`) plus
   least-squares fitting.
4. **Optimize** — merge adjacent curve segments whose combined fit is still
   within tolerance (`opttolerance`).

**Why it matters here.** Step 2 is the part nobody expects. Most tracers walk
the boundary and simplify it; Potrace *searches* for the polygon with the
fewest segments that still describes the shape. Since our cost function is
literally "how many segments," that's an almost perfect match between the
tool's objective and ours.

It's also deterministic, dependency-light, and needs no training data — three
things that make it a defensible baseline.

**In this project.** `trace/potrace.py` (subprocess + a ~40-line SVG path
parser, because Potrace only emits `M`/`L`/`C`/`z`).

**Gotcha.** `opttolerance` and `alphamax` interact. Cranking both is not
"more simplification," it's "more simplification *and* more rounding." Sweep
one at a time (E4).

## D2. Why not a neural tracer?

**What.** There are learned vectorizers (diffusion-based, implicit-neural
tracers, learned SVG generation). They produce gorgeous results.

**Why we don't use one as the baseline.** They optimize **pixel similarity**.
Our cost function is **segment count at fixed pixel similarity**. A learned
tracer that nails the image with 400 segments is strictly worse for us than
Potrace at 90 segments with slightly lower SSIM — because 400 segments is 400
expressions. Optimizing the wrong objective beautifully is still optimizing the
wrong objective.

That's also the honest test we hold the ML stages to: they must move the
*fidelity-vs-cost curve*, not just look nicer.

## D3. Why Bézier and not B-splines or NURBS

**What.** B-splines are smoother, more compact, and locally controllable. NURBS
can represent exact circles.

**Why not here.** Desmos has no spline primitive. A B-spline point requires a
recursive De Boor evaluation with a knot vector — expressible only as a nest of
conditionals, per expression, per curve. A cubic Bézier is a single polynomial
you can write inline. The platform dictates the primitive, not the math.

**Lesson.** The "best" representation is a function of the consumer. This
happens constantly in graphics.

---

# Part E — Desmos as a rendering target

## E1. Parametric equations

**What.** `(x(t), y(t))` traces a curve as t varies. Desmos samples it
adaptively.

**Why it matters here.** A Bézier is not a function `y = f(x)` — it can double
back, loop, and be vertical. Parametric form is the only way to express an
arbitrary curve. It also gives you the domain restriction `{0 <= t <= 1}`
for free, which is exactly the Bézier's domain.

**In this project.** Tier C emitter.

**Gotcha.** Desmos decides how to draw an expression from its *structure*, not
its semantics. `y = f(x)` and `(f(t), g(t))` are different plot types with
different performance characteristics, and which one you get depends on how you
wrote it.

## E2. List broadcasting — the open question

**What.** Desmos evaluates list-valued expressions elementwise, producing
multiple curves from one expression. `y = sin(x) + [0, 1, 2]` draws three
curves.

**Why it matters here.** If the same holds for *parametric* expressions with
list-valued control points, all your Béziers collapse into a handful of
expressions and the expression axis nearly vanishes. That's a huge win — and
it's **not documented**.

**In this project.** Experiment **E1**. Until it reports, the architecture
assumes it does *not* work and the default tier doesn't depend on it.

**The deeper lesson.** Even if batching works, it doesn't reduce the number of
curves *evaluated* per frame — only the number of rows in the sidebar. So
"expression count" and "frame time" are different costs, and a metric that
looks like it wins might not. This is the exact trap the 3D cost model exists
to prevent.

## E3. The cost model

**What.** `cost ≈ a·expressions + b·geometry + c·fills`, with unknown
constants and an unknown ceiling.

**Why it matters here.** Every design decision in the project is a bet about
which term dominates. Tier P bets on *expressions* being expensive. E6 measures
whether that bet was right.

**In this project.** [ADR-003](10-decisions.md), E6, the `pan_latency_ms` metric.

**Gotcha.** Benchmarks on your laptop are not benchmarks on a school Chromebook,
which is where Desmos actually runs. Note the target hardware or the number
means nothing.

---

# Part F — Measurement

## F1. Why SSIM and not MSE or PSNR

**What.** MSE is the average squared pixel difference. PSNR is a log of it.
SSIM compares **local luminance, contrast, and structure** over a sliding
window, which makes it far more tolerant of small shifts and far less tolerant
of structural changes.

**Why it matters here.** Our failure modes are *geometric*: an outline half a
pixel off, a corner slightly rounded. MSE punishes a 1px shift almost as hard
as a wrong shape, and it actively rewards blur (a blurred image has low MSE to
a slightly-off original, but looks terrible). SSIM degrades more like a human
does, and it's what reviewers expect to see.

**In this project.** `evaluate/metrics.py`, primary metric.

**Gotcha.** SSIM over-rewards flat regions. A mostly-blank image with one wrong
blob can score 0.85. That's not a bug in SSIM, it's a mismatch with what we
care about — which is why **boundary IoU** is reported alongside. If SSIM is
high and boundary IoU is low, you've painted a flat approximation that doesn't
line up, and you should trust the IoU.

## F2. IoU, and boundary IoU specifically

**What.** Intersection over union: `|A ∩ B| / |A ∪ B|`. Boundary IoU does it on
*dilated edge maps* instead of filled regions.

**Why it matters here.** Filled-region IoU is dominated by area, so one huge
correct region hides five wrong small ones. Boundary IoU only looks at where
edges land, which is precisely the thing curve fitting is supposed to get
right. It's the metric most sensitive to the actual algorithm under test.

## F3. Pareto dominance

**What.** Config A dominates B if A is at least as good on every axis and
strictly better on one. The Pareto frontier is the set of non-dominated
configs.

**Why it matters here.** It's the correct way to report a tradeoff without
inventing weights. "At 50 expressions the best SSIM is 0.71; at 200 it's 0.83"
is a claim nobody can argue with. "Our method is better" is a claim that
invites an argument about weights.

**Gotcha.** With three axes the frontier is a *surface*, and any 2D plot is a
slice. Say so in the caption, or you're quietly lying.

## F4. Ablation studies

**What.** Remove one component at a time and re-measure. The delta is that
component's contribution.

**Why it matters here.** "Our pipeline achieves 0.83 SSIM" is uninterpretable.
"Potrace alone: 0.78. +error-greedy budget: 0.81. +DiffVG: 0.83" tells you
where the value is, and would tell you if DiffVG were decoration.

**Gotcha.** Ablations need a *tuned* baseline. Removing a component from an
untuned pipeline measures your tuning, not the component.

## F5. Bootstrap confidence intervals

**What.** Resample your N images with replacement 1000 times, recompute the
statistic each time, take the 2.5th and 97.5th percentiles.

**Why it matters here.** With 10–30 images, a 0.004 SSIM improvement is noise.
A CI tells you that in a way a bare number doesn't, and it costs three lines of
code. If the CI on your improvement crosses zero, you have no result — better
to know at M4 than at writeup time.

**Gotcha.** Report **median + IQR** for the corpus, not mean ± std. SSIM
distributions are left-skewed; one blown-up image drags the mean and the
standard deviation is meaningless.

## F6. Why the harness has two renderers

**What.** A fast approximate renderer and a slow exact one.

**Why it matters here.** You need thousands of renders to sweep, and you need
the reported numbers to describe Desmos rather than your own code. So: fast
renderer for search, slow renderer for truth, plus a *measured correlation*
between them (E2) to prove the fast one is a valid proxy.

**The general lesson.** When your fast proxy and your ground truth are
different systems, the correlation between them is a first-class result, not a
footnote.

---

# Part G — Engineering habits worth stealing

## G1. The intermediate representation

**What.** A single versioned data structure that every stage reads and writes.

**Why it matters here.** It lets you re-run `emit` without re-running `trace`
(seconds instead of minutes), test the emitters without images, and hand-write
a test fixture. It also makes the Go-port question moot: the boundary is JSON.

**The general lesson.** Pipelines get much easier to debug when every stage can
be entered from a file.

## G2. Content-addressed caching

**What.** Key each stage's output on `hash(inputs, params, code_version)`.

**Why it matters here.** A tier sweep with 6 images × 3 tiers re-runs the same
expensive quantization 18 times. Caching makes it 6. This is the difference
between a 5-minute sweep and an hour.

**Gotcha.** `code_version` must be in the key. Otherwise you fix a bug, get
cached results from the buggy version, and spend an afternoon debugging a
problem you already solved.

## G3. Determinism

**What.** Same input + same config → byte-identical output.

**Why it matters here.** Non-determinism makes every comparison in the results
section suspect: did SSIM change because of your change, or because k-means
landed somewhere else? Fixed seeds, sorted iteration, and no `set` ordering in
output paths. Cheap to enforce, expensive to retrofit.

## G4. Headless browser automation as a measurement tool

**What.** Playwright drives a real browser, waits for the real renderer, and
screenshots the canvas.

**Why it matters here.** It's the only way to measure the actual artifact.

**Gotcha.** "Wait for the render" is the hard part — a screenshot taken 50 ms
early is a blank canvas and a silently wrong number. Wait on a real signal
(Desmos's `graphChanged` observation plus a settle delay), then sanity-check
the screenshot (pixel variance > 0). Fail loudly; never record a bad number.

---

# Part H — The ML parts, conceptually

## H1. Differentiable rendering

**What.** Normally rasterization is a one-way function: shape → pixels. A
differentiable rasterizer makes it differentiable, so you can compute
`∂pixels/∂control_points` and gradient-descend the shape toward a target image.

**Why it matters here.** It's the principled version of "nudge the control
points until it looks right" — and it does it globally, so a point moves
because it helps the whole image, not just its own local fit. That's something
the greedy fitter fundamentally cannot do.

**The subtle bit worth understanding:** antialiasing is what makes this
possible. A hard-edged shape has zero gradient almost everywhere (moving an
edge 0.1px changes no pixels). Antialiased coverage makes the edge a continuous
function of position, so the gradient exists. Antialiasing isn't just
aesthetics here — it's the thing that makes the optimization well-posed.

**Gotcha.** Optimization is non-convex. Initialization determines the answer,
which is exactly why we start from Potrace instead of from noise. This is the
general principle: **learned methods are refiners, not replacements, when a
strong classical solution exists.**

## H2. Saliency and budget allocation

**What.** Not every region deserves the same error budget.

**Why it matters here.** Uniform ε spends as much geometry on a sky as on an
eye. But the eye is what makes it a portrait.

**The interesting part.** This isn't really a deep-learning problem. Once you
have per-region importance scores, the actual algorithm is **error-greedy
reallocation** — a knapsack: repeatedly move budget from regions where extra
segments buy little error reduction to regions where they buy a lot. Saliency
only sets the *initial* allocation. Expect the greedy reallocation to do most
of the work, and expect a simple edge-density heuristic to capture most of the
saliency.

**The lesson.** Before reaching for a model, ask whether the problem is really
"predict importance" or actually "allocate a budget given importance." Often
it's the second, and the second has a clean algorithm.

---

# Part I — Everything else, one line each

| Concept | What it buys us |
|---|---|
| **k-means++** | Deterministic-ish, better-spread initial centroids than random; fewer bad local minima |
| **MiniBatchKMeans** | 10× faster centroid search on big images, negligible quality loss |
| **Lanczos resampling** | Best-quality downscale; cheaper ones alias and create fake detail |
| **Bilateral / mean-shift filter** | Denoise before quantizing so noise doesn't become 40 contours |
| **Majority-vote smoothing** | Turns speckled cluster assignments into traceable regions |
| **Arc-length parameterization** | Even vertex spacing on polylines; avoids clumping at corners |
| **Chaikin subdivision** | Cheap corner-rounding on raw contours before fitting |
| **Convex hull property** | Free bounding boxes, cheap self-intersection rejection |
| **de Casteljau** | Numerically stable Bézier evaluation; the basis of the flattening used by the self-renderer |
| **Newton–Raphson reparameterization** | The step that makes curve fitting actually fit |
| **Point-in-polygon** | Recovers hole/outer topology from unordered contours |
| **Polygon bleed** | Hides antialiasing seams between adjacent fills |
| **Fill opacity** | Blends away hairline gaps without changing geometry |
| **Ramer–Douglas–Peucker** | The polygon half of "fidelity knob" |
| **MS-SSIM** | Multi-scale SSIM; better match to human judgement on flat-color images |
| **LPIPS** | Perceptual metric via a pretrained net; used once as a sanity check, then dropped |
| **JSON Schema** | Machine-checkable IR contract; lets the viewer validate without Python |
| **Process pools** | Regions are independent; tracing parallelizes trivially |
| **Bootstrap resampling** | Error bars on a 10-image corpus |
| **Playwright** | Ground-truth screenshots of the real renderer |

---

# Part J — What we deliberately don't use, and why

Knowing what you rejected is half of understanding a design.

| Rejected | Why |
|---|---|
| **Gradients / mesh fills** | Desmos can't express them in one expression; faking them costs hundreds of polygons. Documented v1 limitation. |
| **Neural vectorization as the baseline** | Optimizes pixel similarity, not segment count — the wrong objective for our cost function. |
| **Superpixels (SLIC)** | Spatially coherent but color-incoherent: fragments each color into dozens of regions. |
| **B-splines / NURBS** | Not expressible as a single Desmos expression. |
| **Optimal polygon simplification (DP)** | O(n³) for a ~2× vertex improvement that curve fitting then discards. |
| **Go for fit/emit** | The bottleneck is tracing, not fitting. Two toolchains for a 10× speedup on 40 ms of work is a bad trade. |
| **A server / database** | Local files, one HTML page. Complexity must earn its place. |
| **Keyhole cutting (v1)** | Paint-over is two expressions and trivially correct. |
| **Hand-tuned constants** | Every default must cite an experiment, or it's a TODO. |
| **Deep saliency model (v1)** | Edge density is free and probably captures most of it; measure the headroom first. |

---

# Part K — Study order

If you're learning as you build, this order tracks the pipeline:

1. **Raster vs vector, and what vectorization means** (A1, A2)
2. **Lab + ΔE** (B1, B2) — read the CIE Lab Wikipedia page, it's genuinely good
3. **k-means, then the spatial-cleanup reframe** (B3, B4) — implement it once by
   hand on 100 pixels to feel the local-minimum problem
4. **Contours, connected components, topology** (C1, C6)
5. **Douglas–Peucker** (C2) — implement it, it's 20 lines and it's everywhere
6. **Béziers + de Casteljau** (C3) — draw one, move a control point, watch it move
7. **Schneider fitting** (C4) — read the Graphics Gems chapter; implement the
   Newton–Raphson step or you won't understand why it works
8. **Potrace's pipeline** (D1) — read Selinger's paper, especially the optimal
   polygon DP; it's the most elegant part of this whole project
9. **Desmos parametric + lists** (E1, E2) — 30 minutes of poking the API teaches
   more than any doc, including this one
10. **SSIM vs MSE, boundary IoU, Pareto, bootstrap** (F1–F5)
11. **Differentiable rendering** (H1) — the antialiasing-as-gradient point is the
    one that makes it click

## What you'll actually come out knowing

Not "how to use Potrace." The transferable parts:

- How to choose a representation when the *consumer* constrains the math.
- How to turn a vague quality goal into a measurable, sweepeable metric.
- Why a strong classical baseline is the hardest thing to beat and the best
  thing to have.
- How to report a tradeoff honestly (Pareto + CI + ablation) instead of
  claiming a win.
- Where learned methods belong: as refiners with good initialization, not as
  replacements for a solved subproblem.
