# 2026-12-22 — M0 groundwork

**Objective.** Complete the M0 gate: repo skeleton per `docs/11-repo-layout.md`,
`pyproject.toml` with ruff/pytest/import-linter wired, IR v1.0 pydantic models
+ generated JSON Schema + `dcomp validate`, pre-registered 10-image sample
corpus, and `viewer.example.html`.

**Environment.**
- Linux, working dir `/home/ashking/Projects/draw` (git repo initialized, no commits yet)
- Existing `.venv` is Python 3.14.10 with project deps installed as editable
- `potrace` present at `/usr/bin/potrace`

**Commands run.**
```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/gen_schema.py
.venv/bin/python scripts/make_sample_corpus.py
.venv/bin/ruff format .
.venv/bin/ruff check .
.venv/bin/pytest
.venv/bin/lint-imports
.venv/bin/pre-commit install
.venv/bin/dcomp --version
.venv/bin/dcomp validate tests/golden/triangle_ir.json
```

**What was created.**
- `pyproject.toml` — setuptools project `dcomp` v0.1.0, core/api/refine/dev
  extras, `dcomp` console script, ruff + pytest + import-linter config.
- Skeleton packages under `src/dcomp/`: `preprocess`, `quantize`, `trace`,
  `fit`, `ir`, `emit`, `render`, `evaluate`, `refine`, plus `cli.py`,
  `config.py`, `cache.py`, `errors.py`, `pipeline.py`, `assemble.py`.
  Only M0 pieces are implemented; stage modules are docstring stubs for M1+.
- `src/dcomp/ir/model.py` — IR v1.0 pydantic models (`extra="forbid"`),
  finite-coordinate checks, shared vertex/segment adjacency, ring role/parent
  rules, deterministic layer/ring ordering. `ir/io.py` deterministic JSON I/O
  + schema generation. `ir/transform.py` px↔graph transform.
- `src/dcomp/config.py` — `RunConfig` + YAML loading with precedence
  CLI > YAML > defaults. `cache.py` — content-addressed `.cache` helper.
- `src/dcomp/cli.py` — `dcomp --version`, `dcomp validate FILE`.
- `schema/ir-1.0.json` — generated from pydantic models.
- `assets/samples/` — 10 pre-registered images (max side ≤ 640) + `manifest.json`
  spanning portrait, logo/mark, landscape, line art, busy texture, low contrast,
  high-contrast graphic, text-heavy, near-monochrome, wide aspect.
- `web/viewer.example.html` — hardcoded triangle expression with `__API_KEY__`
  placeholder, `window.__EXPRESSIONS__` exposed.
- Tests: 34 passing across unit, golden round-trip, and corpus integration.

**Results.**
- `pytest`: 34 passed.
- `ruff check` / `ruff format --check`: clean.
- `lint-imports`: Layered architecture KEPT.
- `dcomp validate tests/golden/triangle_ir.json`:
  `OK ... ir_version=1.0 layers=1 vertices=3 cubics=0`.
- `pre-commit install` installed `.git/hooks/pre-commit`; hooks were fetched.
  `pre-commit run --all-files` skipped everything because no files are tracked
  yet (repo has no commits); will run on first commit.

**Limitations / pending.**
- M0 still needs a Desmos API key to verify `viewer.example.html` renders the
  triangle live. The HTML is in place; no key is stored in the repo.
- Existing `.venv` uses Python 3.14.10 (not 3.12); core deps all import and
  tests pass, so it was used as-is.
- No git commit was made; working tree contains M0 files untracked.
- M1 pipeline stages are not implemented yet.
