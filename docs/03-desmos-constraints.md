# 03 — Desmos constraints

Desmos is an undocumented, moving target. Everything here is tagged:

- **[V]** verified against the public API docs / behaviour we can test in E1
- **[U]** unverified assumption — must be measured before it is load-bearing
- **[C]** community practice — widely observed, not official

---

## 1. The cost model

There is no single "max expressions" number. Real cost is roughly:

```
cost  ≈  a · (# expressions)
       + b · (# distinct geometry evaluations: vertices, curve samples, list lengths)
       + c · (# filled regions, since fills are recomputed per frame)
```

with a browser-dependent constant and a hard ceiling somewhere past a few
thousand expressions. **Which term dominates is exactly what E1–E3 measure.**
Do not hard-code a ceiling; code against the three axes.

Consequences for this project:

- Reducing expressions by batching helps `a`, and may do **nothing** for `b`.
- A 200-expression graph of 5,000-point polygons will feel worse than a
  600-expression graph of 12-point curves. This is the trap the whole
  three-dimensional model exists to avoid.
- Fills are the most expensive geometry and the least important for perceived
  fidelity on textured images. Fill cost is therefore its own budget knob.

---

## 2. What one expression can plot  **[U] — the E1 question**

Desmos infers an expression's *plot type* from its structure. The cases that
matter to us:

| Form | Result | Note |
|---|---|---|
| `y = f(x)` | function curve | lists in `f` broadcast to multiple curves **[C]** |
| `(x(t), y(t)) {0<=t<=1}` | parametric curve | |
| `(x(t), y(t))` with list-valued `x`/`y`, free `t` | **?** N curves, or a point cloud? | **E1** |
| `(L_x, L_y)` with both lists, no free variable | point list | always safe |
| `polygon(L)` where `L` is a list of points | filled polygon | **[C]** works; confirm E1 |
| `polygon(A, B, ...)` | multiple polygons | |
| inequality `y > f(x) {a<x<b}` | filled region | |

**E1** (first thing to run after M1) settles, in order:
1. Does `((1-t)^3 P0.x + ... , ...) {0<=t<=1}` with `P0..P3` point lists of
   length N render N parametric curves?
2. If yes, is it meaningfully faster than N separate expressions at N = 50,
   200, 1000? (Frame time via `requestAnimationFrame` or Playwright trace.)
3. Does `polygon(L)` for a single 200-point list draw correctly, and where is
   the vertex-count performance cliff?

Until E1 reports, the budget model assumes batching is **not** a free win.

---

## 3. Fills and polygons

- A `polygon` is a **single closed loop**. Desmos has no holes, no
  even–odd fill, no multi-subpath semantics you can rely on. **[C]**
- A `polygon` expression carries **both** stroke and fill: `color`,
  `lineWidth`, `lineOpacity`, `lineStyle`, `fill`, `fillOpacity`. **[V]** —
  this is why the default tier is one expression per layer, not two.
- **Holes** (a ring, a letter `O`, a frame) must be handled by one of:
  1. **Keyhole bridge**: cut a zero-width slit from the outer ring to the
     inner ring and concatenate the two loops into one polygon. One
     expression, no holes. Works for arbitrary nesting; requires robust
     winding in the keyhole cutter.
  2. **Paint-over**: draw the hole as a shifted/copied figure after its parent
     with the hole's true color. Two expressions, trivially correct when the
     hole's interior is opaque.
  3. **Inequality ring**: `(r_out)^2 > (x-a)^2+(y-b)^2 > (r_in)^2` — only for
     circles/ellipses.
  Policy: **paint-over by default** (simple, robust, z-order handles it),
  keyhole when expression budget is tight. Keyhole remains a stretch goal
  behind a flag.
- **Self-intersection** is undefined-ish; the area render is browser
  winding-rule dependent. Emitter must reject polygons with crossing edges
  (the fit stage's cleanup guarantees this).
- `fillOpacity` is a float. On busy images, low-opacity fills (0.7–0.95) hide
  seam antialiasing between adjacent colored regions. Default 0.9, sweep in E5.
- **Seams**: adjacent polygons that share an edge produce a hairline
  background-colored gap from antialiasing. Mitigations: (a) draw fills in
  descending area order, (b) inflate each polygon by a fraction of a pixel
  toward its neighbors (a "bleed" pass), or (c) accept and measure it. Seam
  area is tiny but visually loud on dark backgrounds, so it's worth a pass.

---

## 4. Parametric curves

- `(x(t), y(t)) {0 <= t <= 1}` — restrictions use `{...}` braces, after the
  expression. **[V]**
- Desmos samples parametrics adaptively. A cubic with huge control-point
  spread gets more samples; long thin cubics are handled fine.
- Bézier control points for a region that is 200px across land inside or near
  the curve; numerical LaTeX should be emitted to ~3 decimal places in graph
  units (≈ 0.01 px at our scale). More digits increase state size and parse
  time for zero visual gain.
- **Endpoint exactness**: consecutive segments must share endpoints *exactly*
  or you get visible gaps at every joint. The IR stores shared vertices once
  per ring (a vertex list + per-segment indices), not as duplicated
  coordinates. The emitter must round consistently, not independently.

---

## 5. Lists

- Syntax `[a, b, c]`, points `[(x,y), ...]`, indexing `L[1]` is 1-based,
  ranges `[1...N]`. **[V]**
- Lists live inside an expression; they are **not** named variables. The
  closest is a *point list expression* that then gets referenced by id from
  other expressions. **[C]** — this is how multi-expression graphs share
  data: expression `P = [(...)]` is hidden (`hidden: true`) and referenced by
  its assigned name.
- List length practical limit: several thousand elements is slow; keep
  control-point lists < 2000 elements. **[C]**
- State size: `calc.getState()` serializing huge lists can make saved graph
  URLs enormous. Desmos has had share-link length problems historically; keep
  an eye on it in E6.
- **Negative indices/0 indices are invalid** — no silent wraparound. Emit
  `L[1]` not `L[0]` when switching between Python (0-based) and Desmos
  (1-based). A whole class of off-by-one bugs lives here; put an assert in
  the list emitter.

---

## 6. Colors

- API default palette: `#c74440` red, `#2d70b3` blue, `#388c46` green,
  `#6042a6` purple, `#fa7e19` orange, `#000000` black. **[V]**
- `setExpression({color: '#rrggbb'})` accepts arbitrary hex. **[V]**
- Colored lines can be dimmed by `lineOpacity`; hidden expressions still
  compute. Setting `hidden: true` is how data-list expressions are kept out of
  the drawing.
- **Web/API renders polygonal fills slightly differently from the editor?**
  No — same engine. What *does* differ is screenshot resolution; force
  `width/height` in the screenshot call (E2).
- Color fidelity: the pixel's true color comes from the emitted hex, so
  quantization error is the fidelity floor for flat regions. Measure mean ΔE
  per layer alongside SSIM.

---

## 7. The API and keys

- Script: `https://www.desmos.com/api/v1.11/calculator.js?apiKey=KEY`. **[V]**
- Key is free from the Desmos account page. **[C]**
- Keys are **domain-restricted** in production. `localhost` / `127.0.0.1` is
  allowed for development; a `file://` origin may not be. Policy: serve the
  viewer via `python -m http.server` on localhost, never `file://`. **[U]** —
  verify at M1; if `file://` works it's a bonus.
- Core calls used: `new Desmos.GraphingCalculator(el, opts)`,
  `setExpression({id, latex, color, fillOpacity, ...})`, `setExpressions([...])`,
  `removeExpression`, `setMathBounds({left,right,bottom,top})`,
  `getState()`/`setState()`, `screenshot(cb, opts)`, `destroy()`. **[V]**
- `screenshot` returns a data URL. This is the evaluator's ground truth.
- The API has no file import from LaTeX, so `graph.txt` is a copy-paste
  fallback only, not a loader. The viewer is the real "import."

---

## 8. What Desmos *cannot* do (design boundaries)

| Limitation | Consequence for us |
|---|---|
| No holes in polygons | paint-over or keyhole bridge (§3) |
| No z-index control beyond expression order | emitter must emit in deliberate order (bottom layer first) |
| No per-pixel color / gradients in one expression | banding is real; more k or accept |
| No clipping/masking of one expression by another | shared edges must be exact; overlaps cost extra expressions |
| No canvas transparency in saved graphs | composite over white in preprocess |
| No bulk import API | viewer is the import path |
| No documented perf contract | E1–E3 must be run and reported on the actual target browser |
