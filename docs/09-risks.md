# 09 — Risk register

`P` = probability, `I` = impact, both 1–5. `Score = P × I`. Anything ≥ 12 gets
a mitigation that is *already in the plan*, not a good intention.

| # | Risk | P | I | Score | Mitigation | Trigger to act |
|---|---|---|---|---|---|---|
| R1 | Desmos performance cliff arrives far earlier than expected (e.g. 200 expressions) | 3 | 5 | **15** | Tier P default (1 expr/layer); expression count independent of image complexity; E6 measures the cliff at M2 | E6 shows < 10 fps at < 300 expressions → drop fills, cap vertices harder |
| R2 | List-batched parametric Béziers don't work → tier C stays `O(segments)` | 3 | 3 | 9 | Tier P/PL don't depend on it; E1 answers in one afternoon; polyline batching is the guaranteed fallback | E1 says no → PL becomes the top tier, batched design deleted |
| R3 | `pydiffvg` won't build on a modern toolchain | 4 | 3 | **12** | Timebox 1 day; pure-PyTorch polygon rasterizer fallback; per-region CPU mode; stage is optional and isolated | Day 1 of M4 with no working import → switch |
| R4 | Desmos API key domain restriction blocks `localhost`/`file://` | 2 | 3 | 6 | Serve over `http://localhost` (not `file://`); key from env, never committed | M0 viewer fails → test `127.0.0.1` and a registered domain |
| R5 | Polygon fills show visible antialiasing seams between adjacent regions | 4 | 2 | 8 | Bleed pass (inflate 0.25–0.5 px); draw order by descending area; `fillOpacity` < 1 hides it; E5 measures | Seam ΔE > 3 in E5 → enable bleed by default |
| R6 | Holes (rings, letters) render wrong because Desmos polygons have no holes | 4 | 2 | 8 | Paint-over policy: hole is drawn as its own layer after its parent, using its true color; keyhole cutter deferred | Visual QA at M3 shows a filled-in hole |
| R7 | Quantization banding on gradients looks bad and no k fixes it | 4 | 2 | 8 | Accept and document; it's a stated v1 limitation; optional dithering at trace time is a cheap experiment | Corpus median SSIM plateaus while ΔE stays high |
| R8 | Playwright screenshot flakiness (renders before Desmos finishes, or blank canvas) | 3 | 4 | **12** | Wait on a real signal: `calc.observe('graphChanged')` + a settle delay + a pixel-variance check on the screenshot; retry ×3; fail loudly rather than record a bad number | Any blank/near-uniform screenshot in results |
| R9 | Self-render and Desmos disagree enough that the fast loop is useless | 3 | 3 | 9 | E2 gate at r ≥ 0.95; if it fails, self-render is smoke-test-only and sweeps get 10× slower — plan for that | E2 fails → reduce sweep grid, batch overnight |
| R10 | Expression-count metric is measured from the emitter, not the graph, and is wrong | 3 | 4 | **12** | Count from `getState()` in the desmos-render path; assert emitter estimate == actual within tolerance | Any mismatch → fix counter, invalidate that sweep |
| R11 | `opttolerance`/`alphamax` semantics differ from intuition → ε knob is non-monotonic | 3 | 2 | 6 | Unit test asserts segment count is non-increasing in ε; if violated, wrap ε in our own resampling instead of trusting Potrace | Monotonicity test fails |
| R12 | Corpus is too small / too flattering to support any claim | 3 | 4 | **12** | Pre-register 10 at M0, extend to 30 before M3; report per-category small multiples; bootstrap CIs | Any claim with n < 10 → label "anecdotal" |
| R13 | Time sinks in tier C + batched emitter before the baseline is measured | 3 | 3 | 9 | Sequencing rule: no tuning before M2; tier P is the M1 deliverable | Anyone writing emitter code before `metrics.py` exists |
| R14 | k-means is slow enough to dominate runtime | 3 | 2 | 6 | Subsample to ≤ 50k px for centroid search; MiniBatchKMeans; cache by image hash | Quantize > 8 s on a 640px image |
| R15 | Desmos changes the API / deprecates v1.11 | 1 | 4 | 4 | Pin the version string in one constant; the `.txt` fallback and the IR survive any API change | Script 404s |
| R16 | Refinement overfits to the metric (SSIM up, looks worse) | 3 | 3 | 9 | Report boundary IoU + ΔE alongside; qualitative small multiples reviewed by eye; LPIPS sanity check at M3 | SSIM up but boundary IoU flat or down |
| R17 | Fill opacity / color differences make the graph look washed out vs the source | 3 | 2 | 6 | `fillOpacity` sweep (E5); emit the palette's exact hex, never a Desmos default | Side-by-side looks desaturated |
| R18 | Long thin regions produce ugly LaTeX and slow parsing | 3 | 1 | 3 | Round to 3 decimals, normalize `-0`, cap vertices per region | State size > 1 MB |
| R19 | Someone commits the API key | 2 | 4 | 8 | Key only from env/flag; `.gitignore` generated viewers; `viewer.example.html` with `__API_KEY__`; pre-commit secret scan | Any diff containing a key |
| R20 | Scope creep into gradients, text, animation | 4 | 3 | **12** | The "deferred" list in [08](08-roadmap.md) is a hard gate; any addition requires cutting something | A new feature appears in a PR without a cut |

## The three risks that actually decide the project

- **R1** — if Desmos chokes at low expression counts, the whole premise of
  high-fidelity reconstruction collapses. Tier P exists for this.
- **R3** — DiffVG is the most likely schedule killer. Timebox it.
- **R12** — a results section built on 6 images isn't a results section.

Everything else is recoverable in a day.
