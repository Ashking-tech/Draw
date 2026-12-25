# 2026-12-26 — anime split and classical-label patch dataset (`anime_v1`)

## Objective
Steps 1–3 of the real-image fine-tune plan: curate a show-disjoint split of
the user-provided anime frames, generate classical cubic labels per patch,
and save the patch dataset (no model training yet).

## Environment
- Local `.venv`, 8 CPU cores, 6 worker processes.
- Source: `data/anime_images/` — 231 show folders, 82,960 JPGs (~953 MB).
  Original files were left untouched.

## Implementation
- Added `scripts/prepare_anime_dataset.py`:
  - `list_show_images` groups image files by show folder.
  - `choose_split_images` assigns whole shows first, then samples images
    round-robin across each split's shows using a seeded RNG.
  - `_process_image` resizes with existing preprocessing (max side 512),
    extracts the XDoG line map, runs the uncapped classical baseline
    (`threshold=0.35`, `tolerance=1.5 px`) for cubic labels, and tiles
    64×64 patches with stride 56 (edge patches shifted inside image, plus
    zero padding for images <64 px, matching inference).
  - `extract_patch_strokes` keeps up to the 10 longest strokes touching that
    patch, normalizes to `[0, 1]` relative to patch, clips controls to patch
    bounds, drops clipped curves <2 px.
  - Non-empty patches are all kept; empty patches are reservoir-sampled up to
    10% of non-empty count (capped per split) so the model sees some blanks.
  - Writes `patches_{train,val,test}.npz` (`line_map` `(N,1,64,64)` float32,
    `strokes` `(N,10,4,2)` float32, `valid` `(N,10)` bool, `origin_x/y`),
    `manifest.json` (paths, shows, hashes, sizes, split config), and
    `test_hashes.sha256`.
- Added tests `tests/unit/test_real_dataset.py` covering config validation,
  show-disjoint deterministic selection, patch clipping/ranking, empty
  handling, and an end-to-end tiny dataset + hash verification.

## Split and dataset results
Defaults: seed 0, 1,000 train / 150 val / 100 test images, 10 val shows,
15 test shows. Completed in 134.8 s with 6 workers.

| split | shows | images | patches | non-empty | empty | mean active strokes | npz size |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 206 | 1,000 | 18,364 | 17,713 | 651 | 8.86 | 131 MB |
| val | 10 | 150 | 2,770 | 2,661 | 109 | 8.96 | 21 MB |
| test | 15 | 100 | 1,855 | 1,802 | 53 | 9.13 | 14 MB |

- Show overlaps: train↔val 0, train↔test 0, val↔test 0.
- Unique selected paths: 1,250 / 1,250; all manifest show assignments match
  their split's show list.
- All 100 SHA-256 entries in `test_hashes.sha256` re-verified against
  `data/anime_images/`.
- Total output under gitignored `data/real_patches/anime_v1/`: ~165 MB.
- Pilot run (`12/4/3` images) verified arrays, normalized label bounds, and
  median patch label-vs-line-map F1@2px ~0.84 before the full run.

## Verification
- `.venv/bin/pytest -q tests/unit/test_real_dataset.py` — passed.
- `.venv/bin/ruff check` / `ruff format --check` — passed.
- Full suite + lint-imports run after changes (see commit checks).

## Observations / limitations
- Real anime frames are dense: 90%+ of patches have labels, active slots
  average ~9 of 10, and true empty patches are only ~3.5% (below the 10%
  target because there were not enough empty candidates). Fine-tuning may
  need to watch for saturated stroke counts/hallucination.
- Labels are capped at 10 per patch and clipped at patch borders; median
  label render F1 was ~0.84 on the pilot, so some boundary/complex detail is
  intentionally not representable under the fixed contract.
- Test patches were generated for manifest/diagnostic symmetry but must never
  be used for training; full-image evaluation uses the frozen 100 test images
  + hashes.
- Dataset provenance/license is user-supplied; keep these files out of git and
  confirm rights before publishing derived checkpoints or examples.

## Next
Step 4: load `patches_train.npz`/`patches_val.npz`, fine-tune from
`checkpoints/synthetic/scaled/model.pt`, then compare synthetic-only vs
classical baseline vs fine-tuned on the frozen 100 test images.
