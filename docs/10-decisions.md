# 10 — Decision log (ADRs)

Format: context → decision → consequences. Superseded decisions stay in the log.

---

## ADR-001: Potrace vs Schneider

**Status:** Accepted (M0)

**Context.** The sketch had Potrace produce contours and then Schneider's
`FitCurve` fit cubics to them. But Potrace's SVG backend *already* performs
corner detection (`alphamax`), optimal polygon approximation, and least-squares
cubic fitting (`opttolerance`). Its output is `M`/`C`/`L`/`z` — cubics. Running
Schneider over Potrace output means fitting curves to curves: it cannot improve
fidelity, it can only add segments or drift.

**Decision.** Two backends behind one `TraceBackend` interface:

- **A (default): Potrace.** ε maps to `-O/--opttolerance`. Segments arrive
  already fitted. The `fit` stage becomes a segment-*merge* pass, not a
  point-level fit.
- **B (control): raw contours → Schneider.** `findContours` → smooth → corner
  split → `FitCurve(points, ε)`.

Backend B is kept because (i) it gives per-segment ε, which M5's saliency budget
needs, and (ii) it lets us *measure* the redundancy claim instead of asserting
it. E4 reports both on the same Pareto axes.

**Consequences.**
- The `fit` stage is much smaller than originally planned. Good.
- Schneider still has to be implemented for backend B — it's ~200 lines
  (Graphics Gems `FitCurve.c`), and it's the fallback when the Potrace binary is
  missing.
- If E4 shows backend B wins on the Pareto curve, the default flips. The
  interface makes that a config change.

---

## ADR-002: k-means in CIELAB, not RGB

**Status:** Accepted (M0)

**Context.** Quantizing in RGB spends clusters on distinctions the eye can't
see (dark blues) and starves it on ones it can (mid-greens).

**Decision.** Convert sRGB → CIELAB, run k-means on Lab, assign by nearest
centroid, report errors as ΔE.

**Consequences.** +~40 ms per image for the conversion (negligible). Color
fidelity becomes directly measurable in perceptual units, which makes the
"right shapes, wrong colors" failure mode visible in the metrics. Cost: Lab is
not perfectly uniform, so ΔE76 ≈ ΔE2000 only approximately — use ΔE2000 for
reporting, ΔE76 for assignment.

---

## ADR-003: Three-dimensional cost model

**Status:** Accepted (M0)

**Context.** The sketch treated the tradeoff as 2D: fidelity vs expression
count, with list-batching as the lever that collapses expression count. Two
problems: (a) whether Desmos broadcasts lists across *parametric* expressions
is undocumented (E1), and (b) even if it does, a batched expression still
evaluates N curves, so frame time doesn't improve.

**Decision.** Cost is a 3-vector: **(expressions, vertices/evaluations, fills)**.
Report fidelity against all three, present a 2D slice with the third axis
encoded (marker size / separate lines), and rank configs with an explicit
scalarization whose weights are stated.

**Consequences.**
- Tier P is the default because it minimizes *expressions* while keeping
  vertices bounded — it wins on two axes at once.
- No emitter work is justified by "it reduces expression count" alone; it must
  say what it does to the other two.
- The main figure needs a caption that admits it's a slice. That's honest and
  it's fine.

---

## ADR-004: Evaluate the real renderer

**Status:** Accepted (M0)

**Context.** Self-rasterizing the IR is 100× faster and gives a tight inner
loop, but it measures our renderer. Desmos does its own antialiasing, adaptive
parametric sampling, fill compositing, and color handling. A harness that never
looks at the real canvas can report 0.9 SSIM for a graph that looks wrong.

**Decision.** Two renderers. Self-render for iteration; Playwright +
`calc.screenshot()` for every number that appears in the report. Gated by E2
(r ≥ 0.95 agreement) — if the gate fails, self-render is banned from results
entirely.

**Consequences.**
- Sweeps are 20–100× slower. Mitigated by resumable JSONL, cell caching, and
  running sweeps overnight.
- Adds Playwright + a browser to the dependency set, and screenshot flakiness
  becomes a real engineering problem (R8).
- Numbers become defensible. Non-negotiable.

---

## ADR-005: One filled polygon per layer is the default tier

**Status:** Accepted (M0)

**Context.** A Desmos `polygon` expression carries stroke *and* fill in a
single expression. The sketch treated fills as a separate, expensive problem
("polygons with thousands of points are slow"), which is true — but the fix is
a vertex cap, not a separate fill mechanism.

**Decision.** Tier P: one `polygon` per color layer, `fill: true`,
`fillOpacity ≈ 0.9`, capped at ~48 vertices per region. Expression count ==
layer count, independent of image complexity.

**Consequences.**
- The cheapest representation is also the simplest one to implement, so M1
  ships fast.
- Fidelity is bounded by vertex count, not expression count — which is a much
  cheaper currency.
- Real fills with holes still need paint-over (ADR-009).

---

## ADR-006: Shared vertex pool in the IR

**Status:** Accepted (M0)

**Context.** Adjacent Bézier segments must share endpoints *exactly*. Storing
each segment's `p0` independently guarantees visible gaps at joints once
coordinates are rounded for LaTeX.

**Decision.** Each ring stores `vertices: [[x,y],...]` and
`segments: [{v0, v1, c1, c2}]` with integer indices. Rounding happens once, on
the vertex.

**Consequences.** Half the JSON size, exact joints by construction, and the
refinement stage (M4) has an obvious parameterization to optimize over
(ADR-008's joint constraint becomes free). Slightly less convenient to
construct — the assembler does the deduplication.

---

## ADR-007: Stage artifacts + content-hash cache

**Status:** Accepted (M0)

**Context.** Sweeps re-run the same expensive stages (quantize, trace) hundreds
of times with only the emit config changed.

**Decision.** Every stage writes its artifact and is keyed by
`sha256(stage, input hashes, params, code_version)`. `dcomp run` skips cached
stages; `dcomp stage <name> --from <artifact>` runs one stage in isolation.

**Consequences.** A tier sweep becomes emit+render only — minutes instead of
hours. Debugging becomes bisectable by artifact. Cost: cache invalidation must
include `code_version`, or stale artifacts silently poison results (add a
`dcomp cache verify` command).

---

## ADR-008: Python only for v1

**Status:** Accepted (M0)

**Context.** The sketch offered Go for fit/emit, noting DiffVG is PyTorch-only.

**Decision.** No Go in v1. One language, one toolchain, one test suite.

**Consequences.** We give up maybe 10× on the fit stage, which is not the
bottleneck (trace is). We avoid a polyglot build, a serialization boundary, and
two dependency sets. The IR is JSON and language-agnostic, so a Go port of
`emit` remains possible later if it ever matters — it won't, because emit takes
40 ms.

---

## ADR-009: Paint-over for holes, not keyhole cutting

**Status:** Accepted (M0)

**Context.** Desmos polygons are single closed loops with no hole support. Real
images have rings, frames, and letters.

**Decision.** Default: draw the hole as its own layer, after its parent, in its
true color. Keyhole cutting (a zero-width slit joining outer and inner loops
into one polygon) is implemented later behind a flag, only if expression budget
is tight.

**Consequences.** Two expressions instead of one, but trivially correct and
robust to arbitrary nesting. Fails only when the "hole" is not opaque or when
expression budget is the binding constraint. Deferred complexity.

---

## ADR-010: Emit Béziers in the power basis

**Status:** Accepted (M0)

**Context.** The Bernstein form
`(1-t)³x₀ + 3(1-t)²t x₁ + 3(1-t)t² x₂ + t³x₃` is what the sketch proposed. It
is long LaTeX and does more arithmetic per sample than necessary.

**Decision.** Keep the IR canonical (control points — they're the form the
refiner optimizes over and the form that round-trips). Convert to the power
basis at **emit** time. The self-renderer calls the same conversion function so
it measures what ships.

**Consequences.** ~40% shorter LaTeX, fewer operations, smaller state. The
conversion is 6 lines and unit-tested against the Bernstein form at 20 sample
values. Numerical conditioning is fine at our coordinate scale.

---

## ADR-011: Reject-and-revert on self-intersection

**Status:** Accepted (M0)

**Context.** Aggressive ε and gradient refinement both produce self-intersecting
contours, which render as unpredictable winding-rule artifacts.

**Decision.** Any stage that can produce a contour validates it (segment-segment
intersection test, O(n²) on ≤ 100 segments = fine). On failure: revert that
contour to the previous valid version; if none, emit as polygon tier.

**Consequences.** Never ships a visibly broken layer; occasionally gives up a
fidelity gain. A loud warning in `metadata.warnings` so the rate is visible —
if it's high, ε defaults are wrong.
