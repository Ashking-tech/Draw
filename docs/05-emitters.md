# 05 — Emitters

IR → something Desmos accepts. This is where the cost model becomes real.

## Three tiers

| Tier | What it draws | Expressions | Fidelity | Interactivity |
|---|---|---|---|---|
| **P** — `polygon` | 1 filled+stroked polygon per layer, V vertices | `L` | good | best |
| **PL** — `polygon` + curves | coarse fill polygon per layer, plus true cubics for *selected* outlines | `L + k` | very good | good |
| **C** — `curve` | coarse fill polygon per layer, true cubics for *all* outlines | `L + Σseg` (or `L + 1` if E1 batching works) | best | worst |

`L` = layer count (= `k` colors). Tier P's expression count is **independent of
image complexity** — that's the whole trick, and it's why it's the default.

The tier is a single enum in config. All three share the same IR and the same
LaTeX primitives; they differ only in what gets emitted.

### Tier selection heuristic (v2, from E7-lite)

```
if budget_hint == "minimal" → P
else                        → PL, with cubics on the top-N saliency layers
```

E7-lite found PL matched or beat tier C on SSIM for every tested image while
emitting fewer expressions, so automatic C selection is disabled (C remains an
explicit tier option). The default config tier stays P as the interactive
baseline and hard-cap fallback. Details: [15](15-m3-tuning-results.md).

## LaTeX templates

### Polygon (tier P, and the fill in PL/C)

```
\operatorname{polygon}\left(\left(-9.8,-9.9\right),\left(-3.7,-9.9\right),\left(-3.7,9.5\right),\ldots\right)
```

Rules:
- Minimum 3 points; emitter asserts this.
- Coordinates rounded to `precision` (default 3 decimals). Round **once** at
  emit from the shared vertex, never per-segment.
- The loop is emitted open (first point not repeated at the end) — Desmos
  closes polygons implicitly. Verify in E1; if it doesn't, append the first
  point.
- Vertex budget per region: cap at `vertices_per_region` (default 48). Beyond
  ~150 the curve looks identical and interaction suffers.

### Cubic Bézier (tiers PL/C) — **power basis**

Naive Bernstein form is long and slow to parse:

```
\left(\left(1-t\right)^{3}x_{0}+3\left(1-t\right)^{2}tx_{1}+3\left(1-t\right)t^{2}x_{2}+t^{3}x_{3},\ \ldots\right)\left\{0\le t\le1\right\}
```

Convert to the power basis once at emit time:

```
a = -x0 + 3x1 - 3x2 + x3
b =  3x0 - 6x1 + 3x2
c = -3x0 + 3x1
d =  x0
```

→

```
\left(-0.412t^{3}+1.204t^{2}-0.905t+2.5,\ 1.1t^{3}-2.7t^{2}+0.6t-4.0\right)\left\{0\le t\le1\right\}
```

Same curve, ~40% shorter LaTeX, fewer operations per sample, smaller state.
Numerically fine at our scale (|coords| ≤ 20, coefficients ≤ ~120; float64
throughout). The evaluator's self-renderer uses the same conversion so it
measures what ships.

### Batched form (tier C + E1, if it works)

```
P_{0}=\left[\left(x,y\right),\left(x,y\right),\ldots\right]   \quad\text{(hidden)}
P_{1}=\left[\ldots\right],\ P_{2}=\left[\ldots\right],\ P_{3}=\left[\ldots\right]
\left(A t^{3}+B t^{2}+C t+D,\ A' t^{3}+B' t^{2}+C' t+D'\right)\left\{0\le t\le1\right\}
```
where `A..D` are themselves list expressions over `P_i`. This is the design
that makes expression count `O(1)`. **Do not build it before E1 reports.**

## Output artifacts

### 1. `graph.txt` — the fallback

Plain text, one LaTeX expression per line, in draw order, with comments:

```
# dcomp 0.3.1 | 12 layers | tier=polygon | SSIM(target)=0.78
# layer r0001 #2e3b45 area=183.4
\operatorname{polygon}\left(\left(-9.8,-9.9\right),\ldots\right)
# layer r0002 #a1b2c3 area=95.1
\operatorname{polygon}\left(\ldots\right)
```

Purpose: paste-into-desmos, grep-able, diff-able, and the thing you attach to
a bug report. There is no bulk import; this is a convenience, not a loader.

### 2. `viewer.html` — the real import path

Self-contained page: inline JS, inline expression array, no build step, no
external files except the Desmos script.

```html
<script src="https://www.desmos.com/api/v1.11/calculator.js?apiKey=KEY"></script>
<div id="calc" style="width:100%;height:100vh"></div>
<script>
  const EXPRESSIONS = [ /* inlined from IR — no fetch(), works on file:// */ ];
  const BOUNDS = {left:-10, right:10, bottom:-10, top:10};
  const calc = Desmos.GraphingCalculator(document.getElementById('calc'), {
    expressions: true, settingsMenu: false, border: false, lockViewport: false
  });
  calc.setMathBounds(BOUNDS);
  calc.setExpressions(EXPRESSIONS);
</script>
```

- Expressions are **inlined**, not fetched — avoids CORS on `file://` and
  avoids needing a server.
- API key from `--api-key` flag or `DESMOS_API_KEY` env, substituted at
  generate time. Key is **never** committed; `.gitignore` the generated
  viewer if it contains one. Provide `viewer.example.html` with `__API_KEY__`.
- `--viewer-mode overlay` adds the source image as a Desmos **image layer**
  with `opacity: 0.5` behind the graph. This is the single best debugging tool
  in the project: you see exactly where the fit is wrong. Uses
  `calc.setExpression({type:'image', ...})` or a pre-uploaded image URL;
  fallback is a semi-transparent HTML `<img>` positioned over the canvas.
- Generated page also exposes `window.__EXPRESSIONS__` so Playwright can read
  back exactly what was set.

### 3. `state.json` — optional

`calc.getState()` from a successful render, saved for reproducibility. Also
lets us diff "did the emitted graph change" independent of rendering.
Fragile to schema changes upstream; treat as a cache, not a contract.

## Expression objects

Per layer, the API call is roughly:

```js
{
  id: "r0001",
  latex: "\\operatorname{polygon}\\left(...\\right)",
  color: "#2e3b45",
  fillOpacity: 0.9,
  lineOpacity: 1.0,
  lineWidth: 1.5,
  lines: true,
  fill: true,
  points: false,
  hidden: false,
  folderId: "f-layer"     // optional: group by color into folders
}
```

Folders (`folders: true` option) are worth using for anything above ~50
expressions — a collapsed folder of 200 curves renders the same but the
expressions panel stays navigable, which matters for the demo.

## Number formatting

- `precision = 3` decimals in graph units ≈ 0.01 px at our scale. More digits
  buy nothing visually and inflate state.
- `-0.000` must be normalized to `0` (Desmos accepts it but it's noise in
  diffs).
- Never emit scientific notation — Desmos parses it, but it's ugly and long.
- Integers emit without a decimal point (`5`, not `5.000`).

## Budget math (for the report and for `--budget`)

```
expressions(P)  = L
expressions(PL) = L + k_selected
expressions(C)  = L + Σ_segments          [or L + 1 batched]
vertices(P)     = Σ_regions min(V_region, cap)
vertices(PL/C)  = Σ_regions V_region + 4·Σ_segments (control points)
fills           = L                       (fills dominate frame cost)
```

`budget` in the IR is computed by the emitter and written back before the
report is generated, so the report never has to guess.

## Emitter API

```python
class Emitter(Protocol):
    tier: Tier

    def emit(self, doc: Document) -> EmitResult: ...


@dataclass
class EmitResult:
    expressions: list[Expression]  # id, latex, color, flags
    text: str  # graph.txt contents
    budget: Budget
```

One class per tier, all constructed from `Document`. The viewer and the
Playwright harness both consume `EmitResult.expressions` — no duplicated
serialization logic.
