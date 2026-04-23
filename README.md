# drl-eval — Evaluation Framework for Deep Research Lite

Black-box evaluation harness for the Deep Research Lite agent. Captures full traces, scores them with deterministic hard metrics and an LLM judge, and emits a CLI report + HTML viewer.

---

## Setup

```bash
cd submission
pip install -e ".[dev]"
cp .env.example .env   # set ANTHROPIC_API_KEY
```

---

## Usage

```bash
# Run the full suite
python -m eval.cli run cases/

# Run a single case
python -m eval.cli run cases/voyager_happy.yaml

# Run with repeats for flakiness measurement
python -m eval.cli run cases/ --concurrency 2 --repeats 3

# Re-score cached traces (no agent calls)
python -m eval.cli rescore runs/<timestamp>/ --cases cases/

# Re-score committed fixture traces (no agent or judge calls)
python -m eval.cli rescore fixtures/ --cases cases/ --no-judge

# Show regressions between two runs
python -m eval.cli diff runs/<old> runs/<new>

# Open the HTML report in a browser
python -m eval.cli view runs/<timestamp>

# Run framework unit tests
python -m pytest tests/ -v
```

Or via Make:

```bash
make test
make run
make run CONCURRENCY=3 REPEATS=3
make rescore RUN=runs/<timestamp>
make diff PREV=runs/<old> NEW=runs/<new>
make view RUN=runs/<timestamp>
```

---

## Project layout

```
submission/
├── agent/                  # Deep Research Lite agent (unmodified)
├── Makefile
├── pyproject.toml
├── .env.example
├── cases/                  # 20 YAML test cases
├── rubrics/                # 3 LLM judge rubric files
├── fixtures/               # committed sample traces (rescoreable offline)
├── runs/                   # gitignored — per-run traces + HTML reports
├── tests/                  # pytest unit tests for the framework
└── eval/
    ├── cli.py              # typer CLI: run / rescore / diff / view
    ├── models.py           # pydantic v2 models + YAML loader + trace I/O
    ├── runner.py           # asyncio runner + agent adapter + retry logic
    ├── metrics.py          # hard metric registry + LLM judge
    ├── report.py           # rich terminal table + diff + HTML renderer
    └── viewer/templates/
        └── run.html.j2     # single-file HTML trace viewer
```
