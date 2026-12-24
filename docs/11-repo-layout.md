# 11 — Repo layout, CLI, dependencies

## Tree

```
draw/
├── README.md
├── docs/                        # this spec set
├── pyproject.toml
├── Makefile                     # reproduce, sweep, report, lint, test
├── .gitignore                   # .cache/ out/ results/ *.key viewer.html
├── schema/
│   └── ir-1.0.json              # generated, committed
├── src/dcomp/
│   ├── __init__.py              # __version__
│   ├── cli.py                   # argparse/typer entrypoint
│   ├── config.py                # RunConfig, defaults cite experiments
│   ├── cache.py                 # content-hash stage cache
│   ├── errors.py                # StageError
│   │
│   ├── preprocess/
│   │   ├── resize.py
│   │   └── denoise.py
│   │
│   ├── quantize/
│   │   ├── lab.py               # sRGB↔Lab, ΔE
│   │   ├── kmeans.py            # centroid search + assignment
│   │   └── cleanup.py           # merge duplicates, drop tiny layers, 3×3 vote
│   │
│   ├── trace/
│   │   ├── base.py              # TraceBackend protocol
│   │   ├── potrace.py           # subprocess + SVG path parser
│   │   ├── contours.py          # cv2.findContours backend
│   │   └── topology.py          # ring containment (outer/hole/parent)
│   │
│   ├── fit/
│   │   ├── schneider.py         # FitCurve (Graphics Gems)
│   │   ├── merge.py             # segment-pair merging under ε
│   │   ├── resample.py          # arc-length + Douglas–Peucker
│   │   └── validate.py          # self-intersection, degeneracy
│   │
│   ├── ir/
│   │   ├── model.py             # pydantic models
│   │   ├── io.py                # load/save/validate, migrations
│   │   └── transform.py         # px↔graph coords
│   │
│   ├── emit/
│   │   ├── base.py              # Emitter protocol, EmitResult
│   │   ├── latex.py             # number formatting, polygon, bezier
│   │   ├── tier_p.py
│   │   ├── tier_pl.py
│   │   ├── tier_c.py
│   │   ├── textfile.py          # graph.txt
│   │   └── viewer.py            # viewer.html generator
│   │
│   ├── render/
│   │   ├── selfrender.py        # Cairo / cv2.fillPoly
│   │   └── desmos_api.py        # Playwright + screenshot
│   │
│   ├── evaluate/
│   │   ├── metrics.py           # SSIM, MS-SSIM, boundary IoU, ΔE, seams
│   │   ├── sweep.py             # grid, JSONL, process pool, resume
│   │   └── report.py            # figures + tables from JSONL
│   │
│   ├── studio/                  # dcomp ui: stdlib local dashboard
│   │   ├── state.py             # run discovery, artifacts, metrics, config schema
│   │   └── server.py            # HTTP API, artifact serving, background jobs
│   │
│   └── refine/                  # optional extra, never imported by base
│       ├── saliency.py
│       ├── budget.py            # error-greedy reallocation
│       ├── diffvg_refine.py
│       └── torch_poly_raster.py # fallback differentiable rasterizer
│
├── web/
│   ├── viewer.example.html      # __API_KEY__ placeholder
│   └── studio/                  # dcomp ui frontend (no build step)
│       ├── index.html
│       ├── style.css
│       └── app.js
│
├── assets/samples/              # 10 pre-registered images + manifest.json
├── tests/
│   ├── unit/                    # pure functions: lab, latex, fit, validate
│   ├── integration/             # stage contracts on a tiny image
│   └── golden/                  # IR round-trip, byte-identical emit
│
├── out/                         # gitignored, per-run artifacts
├── results/                     # gitignored, sweep JSONL
├── report/                      # gitignored, generated writeup
└── logs/                        # experiment log, dated, committed
```

## Module responsibilities

| Module | Owns | Must not |
|---|---|---|
| `ir` | the contract | import anything but `pydantic`/stdlib |
| `emit` | LaTeX correctness | read files, know about images |
| `render` | pixels | know about Potrace or quantization |
| `evaluate` | numbers | know about emitters, only IR + PNGs |
| `quantize` | color | know about curves |
| `trace` | masks → rings | know about LaTeX or the budget |
| `fit` | geometry reduction | know about Desmos at all |
| `cli` | wiring only | contain algorithms |

Enforced with `import-linter` contracts in CI.

## CLI surface

```bash
# full pipeline
dcomp run IMAGE [-o out/] [--colors 12] [--epsilon 1.0] [--tier polygon]
                [--vertices 48] [--precision 3] [--seed 0] [--config c.yaml]

# one stage, from artifacts
dcomp stage preprocess IMAGE
dcomp stage quantize   --from out/00-pre.png --colors 12
dcomp stage trace      --from out/01-labels.png --backend potrace
dcomp stage fit        --from out/02-regions.json --epsilon 1.0
dcomp stage assemble   --from out/03-regions.json
dcomp stage emit       --from out/04-graph.json --tier curve

# outputs
dcomp view    out/04-graph.json [--api-key $DESMOS_API_KEY] [--overlay IMAGE]
dcomp render  out/04-graph.json --renderer desmos|self -o out/render.png

# measurement
dcomp eval    --render out/render-desmos.png --reference out/00-pre.png
dcomp sweep   --images assets/samples/*.png --grid grid.yaml -o results/run.jsonl
dcomp report  results/run.jsonl -o report/
dcomp ui      -o out [--port 8765]   # local visual inspector

# hygiene
dcomp validate out/04-graph.json
dcomp cache verify | clear
```

Exit codes: `0` ok, `1` stage error (region dropped, run continued), `2` fatal.

## Dependencies

**Core** (must install cleanly, no exotic builds):

```
pillow, numpy, scipy, scikit-image, opencv-python-headless,
pydantic, pyyaml, typer, cairocffi (or pycairo), tqdm
```

Plus the **`potrace` system binary** (`apt install potrace`), invoked via
subprocess so there's no Python binding to compile. Detected at startup; the
contour backend is the fallback.

**Optional `[api]`:** `playwright` (+ `playwright install chromium`).

**Optional `[refine]`:** `torch`, `pydiffvg` (pinned, own environment),
`mediapipe` (face saliency).

**Optional `[dev]`:** `pytest`, `ruff`, `import-linter`, `pre-commit`,
`ipykernel`.

Rule: the base install must produce a graph without `[api]`, `[refine]`, or a
GPU. Everything beyond that degrades.

## Dev setup

```bash
cd draw
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
sudo apt install potrace          # if missing
pre-commit install
dcomp run assets/samples/logo.png
python -m http.server -d out 8000 # then open http://localhost:8000/viewer.html
```

## Testing strategy

| Level | What | Speed |
|---|---|---|
| unit | Lab round-trip, ΔE, number formatting, Bernstein↔power equivalence, Schneider on a known arc, monotonic ε | ms |
| invariant | segment count non-increasing in ε; every polygon ≥ 3 points; no NaN coords; shared endpoints exact | ms |
| golden | IR → LaTeX → byte-identical output for a fixed IR | ms |
| integration | tiny 64×64 image, full pipeline with self-render only | ~2 s |
| e2e | one image through the Desmos API, SSIM sanity floor | ~10 s, nightly only |

CI runs everything except e2e on every push. e2e is nightly because it needs a
key and a browser.

## Logging convention

`logs/YYYY-MM-DD-<topic>.md`, per `AGENTS.md`: date, objective, environment,
exact commands, observations, results, limitations. Every sweep gets a log
entry pointing at its `results/*.jsonl` and the commit hash. This is what makes
the writeup reproducible six weeks later.
