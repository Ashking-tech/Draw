.PHONY: install test lint schema corpus reproduce sweep report cache-clear

install:
	pip install -e ".[dev]"
	pre-commit install

test:
	pytest

lint:
	ruff check .
	ruff format --check .
	lint-imports

schema:
	python scripts/gen_schema.py

corpus:
	python scripts/make_sample_corpus.py

# M6: one command that regenerates every number in the writeup.
reproduce:
	@echo "TODO(M6): fixed-seed sweep + report generation"

sweep:
	@echo "TODO(M2): dcomp sweep --images assets/samples/*.png --grid grid.yaml -o results/run.jsonl"

report:
	@echo "TODO(M2): dcomp report results/run.jsonl -o report/"

cache-clear:
	rm -rf .cache
