# 04 — IR and data contracts

The IR is the spine of the project. Every emitter and the evaluator consume it;
nothing else is shared. It is versioned, schema-validated, and self-describing.

## Design rules

1. **Graph coordinates only.** The IR stores Desmos graph units (y-up, origin
   at image centre). The pixel↔graph transform lives in `metadata.transform`
   so the evaluator can invert it. No stage downstream of `assemble` may think
   in pixels.
2. **Shared vertices, indexed segments.** Endpoints are stored once per ring
   and referenced by index. This is what guarantees exact joints (§4 of
   [03-desmos-constraints.md](03-desmos-constraints.md)) and halves the JSON.
3. **Deterministic ordering.** Layers sorted by `(z asc, area desc, id)`. Rings
   by `(role: outer first, area desc)`. Segments by traversal order. A dict
   iteration must never leak into output.
4. **Provenance in every document.** `metadata` carries config, code version,
   source hash, and per-stage timings. A graph.json is a complete record of
   how it was made.
5. **Additive evolution.** New fields are optional with defaults; breaking
   changes bump `ir_version` and require a migration function. No silent
   reinterpretation.

## Schema (v1.0)

```jsonc
{
  "ir_version": "1.0",

  "metadata": {
    "created_utc": "2026-12-21T21:40:00Z",
    "code_version": "0.3.1",
    "source": {
      "path": "assets/samples/portrait.jpg",
      "sha256": "9f2c…",
      "width_px": 640,
      "height_px": 640
    },
    "config": {
      "colors": 12,
      "epsilon": 1.0,
      "tier": "polygon",
      "vertices_per_region": 48,
      "trace_backend": "potrace",
      "fill_opacity": 0.9,
      "seed": 0
    },
    "stage_timings_ms": { "preprocess": 120, "quantize": 3400, "trace": 9100, "fit": 800, "emit": 40 },
    "warnings": ["region r0031 dropped: self-intersecting contour"]
  },

  "coordinate_system": {
    "type": "graph",
    "units_per_px": 0.015625,
    "origin_px": [320, 320],
    "y_axis": "up",
    "view_bounds": { "left": -10, "right": 10, "bottom": -10, "top": 10 }
  },

  "budget": {
    "expressions": 12,
    "vertices": 4212,
    "curves": 0,
    "fills": 12,
    "estimated_state_bytes": 61240
  },

  "layers": [
    {
      "id": "r0001",
      "z": 0,
      "color": { "hex": "#2e3b45", "lab": [26.1, -3.2, -8.4], "name": "slate" },
      "area": 183.4,
      "bbox": [-9.8, -9.9, 6.1, 19.4],
      "saliency": 1.0,
      "opacity": 1.0,
      "fill_opacity": 0.9,

      "rings": [
        {
          "id": "r0001/a",
          "role": "outer",
          "parent": null,
          "closed": true,
          "area": 183.4,

          "vertices": [
            [-9.80, -9.90],
            [-3.70, -9.90],
            [-3.70,  9.50]
          ],

          "segments": [
            { "kind": "line",  "v0": 0, "v1": 1 },
            { "kind": "line",  "v0": 1, "v1": 2 },
            { "kind": "cubic", "v0": 2, "v1": 0,
              "c1": [-2.90,  9.90],
              "c2": [-9.20,  9.90] }
          ],

          "sampled": null
        }
      ]
    }
  ]
}
```

### Field notes

| Field | Why it exists |
|---|---|
| `role` | `outer` vs `hole` drives the emitter's paint-over / keyhole policy |
| `parent` | ring id of the containing ring; `null` for outer |
| `segments[].v0/v1` | indices into `vertices`; **shared** between adjacent segments |
| `segments[].c1/c2` | cubic control points in graph coords, only for `kind: cubic` |
| `sampled` | optional pre-computed polyline for tier 0; `null` means "sample on emit" |
| `saliency` | M5 error-budget weight, default 1.0 so v1 is unaffected |
| `budget.estimated_state_bytes` | early warning for share-link/state bloat (§5 of 03) |
| `coordinate_system.view_bounds` | emitted into the viewer's `setMathBounds` |

## Intermediate artifacts

Each stage writes a partial document so stages can be re-run in isolation.

| File | Shape | Producer → consumer |
|---|---|---|
| `out/00-pre.png` | image | preprocess → quantize |
| `out/01-labels.png` | palette-index image | quantize → trace |
| `out/01-palette.json` | `[{hex, lab, area_px}]` | quantize → trace |
| `out/02-regions.json` | `{layers: [...]}` without `budget`/`coordinate_system` | trace → fit |
| `out/03-regions.json` | same, simplified | fit → assemble |
| `out/04-graph.json` | full IR v1.0 | assemble → everything |
| `out/graph.txt` | LaTeX lines | emit |
| `out/viewer.html` | self-contained page | emit |
| `out/render-self.png` | our rasterization | render |
| `out/render-desmos.png` | Playwright screenshot | render |
| `out/report.json` | metrics | evaluate |

## Validation

- `pydantic` models with `extra="forbid"` for the IR. A typo'd field is a hard
  error, not a silently ignored key.
- A JSON Schema is generated from the models (`model_json_schema()`) and
  committed to `schema/ir-1.0.json` so non-Python consumers (the viewer, any
  future Go port) can validate.
- `dcomp validate out/04-graph.json` is a supported command.

## Why JSON and not a binary format

The IR is small (tens of KB), read by humans during debugging, read by
JavaScript in the viewer, and diffed in git when a regression appears. Binary
would save nothing and cost debuggability.

## Why not store both representations

A region is either polygon-ish or cubic-ish at emit time, and `segments`
expresses both (`line` is a degenerate cubic). Storing two parallel
representations invites them to disagree. The tier decides how to *interpret*
`segments`; the data stays single-source.
