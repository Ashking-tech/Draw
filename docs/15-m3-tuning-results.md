# 15 — M3 tuning results

All M3 sweeps were run offline with the **self-render proxy** (E2 gate:
Pearson `r = 0.99247` over 30 matched Desmos/self configs). The corpus is the
pre-registered 10-image set in `assets/samples/`. Raw JSONL lives in
`results/m3/` (gitignored); the tables below are the tracked summary.

## Defaults and decisions

| Setting | Default | Evidence |
|---|---:|---|
| `colors` | `12` | E3: SSIM/MS-SSIM plateau near k=12 with the best cost knee |
| `epsilon` | `1.0` | E4: median SSIM peak (0.5845); curves fall monotonically with ε |
| `tier` | `polygon` | E7: safe interactive baseline and hard-cap fallback |
| `fill_opacity` | `1.0` | E5: best median SSIM (0.6302) and lowest ΔE (3.34) |
| `bleed_px` | `0.0` | E5: bleed reduced SSIM and raised seam ΔE at every opacity |
| `pl_top_layers` | `4` | E7-lite: top-4 PL matched/beat C on every tested image at lower cost |
| `max_expressions` | `5000` | E6: tested ceiling; covers tier-P corpus max (texture 4780) |
| `max_vertices` | `70000` | E6 + E3: covers tier-P corpus max (texture 63675) |
| `vertices_per_region` | `48` | E1 / existing spec cap |
| `precision` | `3` | Spec: ~0.01 px at graph scale; more digits buy nothing |
| `seed` | `0` | Determinism contract (S5) |
| `trace_backend` | `potrace` | Backend A from M1 |
| `max_side` | `640` | Pre-registered corpus preprocessing bound |

Tier-selection heuristic (`dcomp.ir.selection.select_tier`) from E7:

- `budget_hint == "minimal"` → `polygon`
- otherwise → `pl` (automatic `curve` selection disabled; tier C stays an
  explicit user choice).

## E3 — color count (tier P, ε=1.0, 100 rows)

| k | median SSIM | median MS-SSIM | median boundary IoU | median expressions | median vertices |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.5819 | 0.6298 | 0.2695 | 408.0 | 7385.0 |
| 8 | 0.5881 | 0.6624 | 0.4330 | 978.0 | 16645.0 |
| 12 | 0.5870 | 0.6867 | 0.4569 | 1222.5 | 22214.0 |
| 14 | 0.5940 | 0.6800 | 0.4683 | 1497.0 | 24874.0 |
| 16 | 0.5869 | 0.7005 | 0.4785 | 1750.0 | 29087.0 |
| 24 | 0.5839 | 0.7329 | 0.5237 | 2209.0 | 34405.5 |

Decision: keep `colors=12`. SSIM is already flat from k≈8–24; k=14 buys
+0.007 SSIM for +22% expressions, while MS-SSIM/IoU continue improving slowly
and are reported but not the binding default.

## E4 — ε / segment merge (tier C, k=12, 60 rows)

| ε | median SSIM | median curves | median expressions | median vertices |
|---:|---:|---:|---:|---:|
| 0.3 | 0.5823 | 6689.0 | 7911.5 | 39723.5 |
| 0.5 | 0.5838 | 5868.0 | 7090.5 | 36219.0 |
| 1.0 | 0.5845 | 5650.0 | 6872.5 | 32006.5 |
| 2.0 | 0.5832 | 4963.5 | 6355.0 | 35354.5 |
| 4.0 | 0.5810 | 4604.5 | 5996.0 | 50870.0 |
| 8.0 | 0.5750 | 4404.0 | 5795.5 | 57034.0 |

Decision: `epsilon=1.0`. Segment counts decrease monotonically as ε grows,
but do **not** follow `segments ∝ 1/√ε` on this corpus (6689 → 4404 across a
27× ε range): Potrace already emits a compact cubic chain and the merge pass
stops when no adjacent pair fits under ε. Vertices rise at large ε because
coarser merged cubics are resampled by coarse-fill simplification.

## E5 — fill opacity × seam bleed (tier P, k=12, ε=1.0, 120 rows)

| fill_opacity | bleed_px | median SSIM | median seam ΔE | median mean ΔE |
|---:|---:|---:|---:|---:|
| 0.7 | 0.0 | 0.6087 | 9.834 | 13.58 |
| 0.7 | 0.25 | 0.6050 | 10.296 | 13.44 |
| 0.7 | 0.5 | 0.6021 | 10.966 | 13.31 |
| 0.85 | 0.0 | 0.5908 | 9.508 | 8.07 |
| 0.85 | 0.25 | 0.5781 | 10.262 | 7.99 |
| 0.85 | 0.5 | 0.5755 | 10.920 | 7.93 |
| 0.9 | 0.0 | 0.6038 | 9.516 | 5.85 |
| 0.9 | 0.25 | 0.5870 | 10.268 | 5.82 |
| 0.9 | 0.5 | 0.5735 | 10.923 | 5.83 |
| **1.0** | **0.0** | **0.6302** | 9.583 | **3.34** |
| 1.0 | 0.25 | 0.6064 | 10.332 | 3.33 |
| 1.0 | 0.5 | 0.5805 | 10.978 | 3.34 |

Decision: `fill_opacity=1.0`, `bleed_px=0.0`. The seam-bleed pass remains
available and tested, but under the measured rasterization it reduces SSIM and
increases seam ΔE at every opacity tested. (0.85, 0.0) has the lowest seam ΔE
by 0.075 but much worse color ΔE and SSIM.

## E6 — performance ramp (35 synthetic rows)

Self-render frame ms (median of 3 frames) for fixed-content regular polygons:

| expressions | 24 verts | 48 verts | 96 verts | 400 verts |
|---:|---:|---:|---:|---:|
| 50 | 61.7 | 60.0 | 69.1 | 111.8 |
| 200 | 73.7 | 72.4 | 97.7 | 246.0 |
| 1000 | 53.5 | 83.9 | 145.8 | 522.5 |
| 2000 | 91.5 | 152.6 | 274.7 | 1047.4 |
| 5000 | 208.2 | 358.0 | 695.8 | 2522.1 |

Decision: `max_expressions=5000`, `max_vertices=70000`. 5000 is the tested
ramp ceiling (~208 ms at 24 verts, ~358 ms at 48 verts). 70k vertices covers
the full-corpus tier-P maximum (texture: 4780 expressions / 63675 vertices);
E6 measures 48k vertices at ~84–91 ms and 96k at ~146 ms. Desmos pan-latency
probes were not run; these are self-render timings.

## E7-lite — tier crossover (8 images, k=12, ε∈{1,2}, 48 rows)

`E7` was run in a lighter 8-image form (outliers `landscape` and `monochrome`
omitted because their PL/C cells took minutes each) at ε=1.0 and 2.0.

Median at ε=1.0:

| tier | n | median SSIM | median expressions | median curves | median vertices |
|---|---:|---:|---:|---:|---:|
| polygon (P) | 8 | 0.5870 | 1014.5 | 0 | 18688.0 |
| **pl** | 8 | **0.7262** | 3001.0 | 1803.0 | 15653.5 |
| curve (C) | 8 | 0.6732 | 5229.5 | 4215.0 | 26054.0 |

Per-image ε=1.0, SSIM (expressions):

| image | P | PL | C |
|---|---|---|---|
| graphic | 0.503 (7) | 0.755 (53) | 0.754 (57) |
| lineart | 0.603 (5) | 0.609 (145) | 0.609 (145) |
| logo | 0.743 (706) | 0.779 (1616) | 0.741 (3729) |
| lowcontrast | 0.868 (640) | 0.864 (2885) | 0.863 (2981) |
| portrait | 0.444 (1323) | 0.526 (3272) | 0.442 (6730) |
| text | 0.571 (2333) | 0.697 (6880) | 0.560 (10542) |
| texture | 0.763 (4780) | 0.780 (13802) | 0.738 (19841) |
| wide | 0.348 (1460) | 0.429 (3117) | 0.348 (7529) |

Decision: PL dominates C on every tested image (equal or higher SSIM with
fewer expressions); PL is the non-minimal heuristic tier, `curve` stays
explicit-only, and `pl_top_layers=4` is retained. Default `tier` remains
`polygon` as the documented interactive baseline/fallback.

## Pareto figure (three tiers)

Matched rows at k=12, ε=1.0 were combined into `results/m3/pareto.jsonl`
(E3 tier P n=10, E4 tier C n=10, E7-lite tier PL n=8) and rendered with:

```bash
.venv/bin/dcomp report results/m3/pareto.jsonl -o results/m3/report
```

Output: `results/m3/report/index.html` plus `figures/pareto.png`, per-image
Pareto figures, qualitative images, `metrics.json`, and tables. It covers all
10 images for P/C and 8 images for PL; the two omitted PL cells are the E7
outlier limitation above. Aggregate medians at matched settings:

| tier | images | expressions (med) | vertices (med) | SSIM (med) | SSIM IQR |
|---|---:|---:|---:|---:|---|
| polygon | 10 | 1222.5 | 22214.0 | 0.5870 | 0.5157–0.7583 |
| pl | 8 | 3001.0 | 15653.5 | 0.7262 | 0.5882–0.7791 |
| curve | 10 | 6872.5 | 32006.5 | 0.5845 | 0.5154–0.7398 |

Threats / limits: M3 numbers use the self-render proxy, not real Desmos
screenshots; E7 is the lighter 8-image subset; E6 has self frame times only
(no pan-latency); E3/E4/E7-lite were run at the pre-E5 sweep defaults
(`fill_opacity=0.9`, `bleed_px=0.25`) for matched comparison, while the
shipped defaults are now E5's `1.0/0.0`; and the report's qualitative panels
show existing self-render artifacts.
