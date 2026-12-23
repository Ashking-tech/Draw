# 2026-12-21 — Spec planning: Desmos image→equations compiler

**Objective.** Turn the architecture sketch (quantize → Potrace → Schneider →
Desmos emit → SSIM evaluation) into a complete, buildable specification:
architecture, stage contracts, IR, emitters, evaluation harness, roadmap, risk
register, decision log.

**Environment.**
- Linux, working dir `/home/ashking/Projects/draw` (empty, created same day)
- Python 3.14.10
- `potrace` present at `/usr/bin/potrace`
- `cv2` **not** installed (pipeline will need `opencv-python-headless`)

**Actions.**
1. Inspected `/home/ashking/Projects`; `draw/` was empty and freshly created →
   used as project root.
2. Verified toolchain assumptions above.
3. Wrote 14 specification documents (`docs/00`–`docs/13`) plus root `README.md`.
4. Added `docs/13-concepts-and-why.md` — learning-oriented companion covering
   why each technique is used, why the obvious alternatives were rejected, and
   a suggested study order.

**Key findings / corrections to the original sketch.**

| # | Issue | Resolution |
|---|---|---|
| 1 | Potrace already fits Béziers (`alphamax`, `opttolerance`), so Schneider-on-top is fitting curves to curves | Two backends behind one interface; Potrace default, Schneider as control path (ADR-001) |
| 2 | List-batched *parametric* Béziers are undocumented in Desmos; and batching doesn't reduce evaluation cost even if it works | Cost modelled as 3D (expressions, vertices, fills); batching demoted from assumption to experiment E1 (ADR-003) |
| 3 | Self-rasterized SSIM measures our renderer, not Desmos | Two renderers, gated by E2 (r ≥ 0.95); Playwright screenshots are ground truth (ADR-004) |
| 4 | A `polygon` expression carries stroke *and* fill, so fills aren't a separate expensive problem | Tier P = 1 expression per layer, vertex-capped (ADR-005) |
| 5 | Desmos polygons have no holes | Paint-over by default, keyhole cutting deferred (ADR-009) |

**Results.** Spec complete. No code written. 13 docs, 11 ADRs, 20 risks,
8 experiments (E1–E8) with decisions attached.

**Limitations / open questions.**
- Desmos performance ceilings are undocumented and unmeasured; E1–E3 must run
  before any default is trusted.
- `pydiffvg` build feasibility on a current toolchain is unknown (risk R3,
  timeboxed to 1 day).
- Sample corpus not yet collected (M0 task, must be pre-registered).

**Next.** M0: repo skeleton, `ir/` models + schema, sample corpus, API key.
Then M1: end-to-end tier P spike.
