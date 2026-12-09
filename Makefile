PYTHON ?= python

.PHONY: help lint typecheck test verify-phase1 clean

help:
	@echo "Targets: lint, typecheck, test, verify-phase1, clean"

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest

verify-phase1: lint typecheck
	$(PYTHON) -m pytest tests/test_phase1_infra.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
