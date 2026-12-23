# 01 — Architecture

## System diagram

```
                          ┌──────────────────────────────────────────┐
                          │              dcomp (CLI)                 │
                          └───────────────────┬──────────────────────┘
                                              │
   ┌──────────────────────────────────────────▼───────────────────────────────────────────┐
   │                                  PIPELINE (stages)                                   │
   │                                                                                      │
   │  ┌───────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌───────────┐          │
   │  │ preprocess│──►│ quantize │──►│  trace   │──►│   fit    │──►│ assemble  │──┐       │
   │  │  resize   │   │ k-means  │   │ potrace/ │   │ schneider│   │   IR      │  │       │
   │  │  sRGB→Lab │   │  Lab     │   │ contours │   │ simplify │  │           │  │       │
   │  └───────────┘   └──────────┘   └──────────┘   └──────────┘   └───────────┘  │       │
   │        │              │              │              │              │        │       │
   │        │              │              │              │              ▼        │       │
   │        │              │              │              │        ┌──────────────┐│       │
   │        │              │              │              │        │  IR (JSON)   ││       │
   │        │              │              │              │        └──────┬───────┘│       │
   └────────┼──────────────┼──────────────┼──────────────┼───────────────┼────────┘       │
            │              │              │              │               │                │
            ▼              ▼              ▼              ▼               ▼                │
      ┌──────────────────────────────────────────────────┐   ┌────────────────────┐       │
      │            EMITTERS  (IR → artifact)             │   │   EVALUATION       │       │
      │  ┌────────────┐ ┌──────────┐ ┌───────────────┐   │   │  ┌──────────────┐  │       │
      │  │ latex/txt  │ │ viewer   │ │ state.json    │   │   │  │ self-render  │  │       │
      │  │ (3 tiers)  │ │ .html+js │ │ (API import)  │   │   │  │ (fast proxy) │  │       │
      │  └────────────┘ └──────────┘ └───────────────┘   │   │  └──────┬───────┘  │       │
      └──────────────────────────────────────────────────┘   │         │          │       │
                                                             │  ┌──────▼───────┐  │       │
      ┌──────────────────────────────────────────────────┐   │  │ desmos-render│  │       │
      │            OPTIONAL / LEARNED  (M4–M5)           │   │  │ (Playwright) │  │       │
      │  ┌────────────┐ ┌──────────────┐ ┌────────────┐  │   │  └──────┬───────┘  │       │
      │  │ saliency   │ │  DiffVG      │ │ budget     │  │   │         │          │       │
      │  │ (edges/ML) │ │  refine      │ │ allocator  │  │   │  ┌──────▼───────┐  │       │
      │  └────────────┘ └──────────────┘ └────────────┘  │   │  │ metrics +    │  │       │
      └──────────────────────────────────────────────────┘   │  │ sweep + plot │  │       │
                                                             │  └──────────────┘  │       │
                                                             └────────────────────┘       │
                                                                                          │
   └──────────────────────────────────────────────────────────────────────────────────────┘
```

## Layering rule

Dependencies point **downward only**. No cycles. This is enforced by
`import-linter` in CI.

```
cli
 ├─ pipeline        (orchestration; owns the stage order, caching, config)
 │   ├─ preprocess
 │   ├─ quantize
 │   ├─ trace
 │   ├─ fit
 │   └─ assemble
 ├─ ir             (pure data + schema; depends on nothing)
 ├─ emit           (ir → text/html; depends only on ir)
 ├─ render         (ir → png; depends only on ir)
 ├─ evaluate       (render + metrics; depends on ir, render)
 └─ refine         (ir → ir; optional, heavy deps isolated)
```

`ir` has **zero** third-party dependencies beyond `pydantic`/`dataclasses`.
That makes it the stable contract every other module talks through, and it
means the emitters and the evaluator can be developed in parallel by different
people with no coupling.

## Stage contracts

Each stage is a pure function over files/objects. Nothing reaches across a
stage boundary.

| Stage | Signature | Artifact on disk |
|---|---|---|
| preprocess | `Image → Image` | `out/00-pre.png` |
| quantize | `Image → Labels + Palette` | `out/01-labels.png`, `out/01-palette.json` |
| trace | `(Labels, Palette) → List[Region]` | `out/02-regions.json` |
| fit | `List[Region] → List[Region]` (curves replaced) | `out/03-regions.json` |
| assemble | `List[Region] → Document` | `out/04-graph.json` (the IR) |
| emit | `Document → str / files` | `out/graph.txt`, `out/viewer.html` |
| render | `Document → Image` | `out/render-self.png`, `out/render-desmos.png` |
| evaluate | `(Image, Image) → Metrics` | `out/report.json` |

**Every stage writes its artifact.** This is non-negotiable — it makes the
pipeline debuggable stage-by-stage (`dcomp stage fit --from out/02-regions.json`)
and makes sweeps cheap, because you re-run only the stage you changed.

## Caching

Stage artifacts are keyed by a hash of `(stage, input artifacts, params,
code version)`. `dcomp run` skips stages whose cache entry exists. This turns a
tier sweep from *N × full pipeline* into *N × emit + render*, which is the
difference between a 4-hour sweep and a 5-minute one.

Implementation: content-addressed directory under `.cache/`, one JSON manifest.
No external dependency.

## Configuration

Single `RunConfig` dataclass, serialized into the IR metadata so every output
artifact is self-describing. Precedence: CLI flag > `--config yaml` > defaults.
No environment variables except secrets (Desmos API key).

## Parallelism

- Per-region tracing and fitting are independent → `concurrent.futures.ProcessPoolExecutor`,
  `workers = os.cpu_count()`.
- The sweep harness is the real parallelism target: each `(image, config)`
  cell is independent → process pool, results appended to a JSONL file.
- Everything deterministic: fixed seeds, sorted iteration over regions,
  no `set` iteration order leaking into output.

## Failure isolation

Every stage can raise `StageError(stage, region_id, cause)`. The pipeline
records it, **drops that region**, and continues — a bad contour should not
kill a 40-minute run. The report lists dropped regions so failures are visible,
not silent.

## What is deliberately *not* in the architecture

- **No service, no server, no database.** Local files only. The viewer is a
  static HTML page.
- **No plugin system.** The three tiers are enum values, not an abstraction.
  Add abstraction when there is a fourth tier.
- **No dependency injection framework.** Functions take arguments.
