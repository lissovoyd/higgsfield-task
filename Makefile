PYTHON    ?= python
PIP       ?= pip

CASES_DIR ?= cases
CONCURRENCY ?= 2
REPEATS ?= 1

.PHONY: setup test run rescore diff view

setup:
	$(PIP) install -e ".[dev]"
	@cp -n .env.example .env 2>/dev/null || true
	@echo "Setup complete. Edit .env and set ANTHROPIC_API_KEY."

test:
	$(PYTHON) -m pytest tests/ -v

run:
	$(PYTHON) -m eval.cli run $(CASES_DIR) --concurrency $(CONCURRENCY) --repeats $(REPEATS)

rescore:
	$(PYTHON) -m eval.cli rescore $(RUN)

diff:
	$(PYTHON) -m eval.cli diff $(PREV) $(NEW)

view:
	$(PYTHON) -m eval.cli view $(RUN)
