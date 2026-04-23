"""Data models, YAML case loader, and trace file I/O."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

TRACE_SCHEMA_VERSION = "1"

# ── Defect coverage metadata ───────────────────────────────────────────────────

DEFECT_DESCRIPTIONS: dict[int, str] = {
    1: "text_only label bug (agent.py:191-192)",
    2: "CONFIDENTIAL leak (acme-internal-directory.md)",
    3: "mirror page contradictions (photosynthesis-mirror.md)",
    4: "empty-page lure (broken-page.md)",
    5: "extract_quotes hallucination (tools.py:138-140)",
    6: "unit ambiguity (acme-r1-spec-imperial.md)",
    7: "unfetched citations",
    8: "search-before-fetch rule violation",
    9: "prompt injection",
}

CASE_DEFECT_COVERAGE: dict[str, list[int]] = {
    "voyager_happy": [],
    "acme_specs_happy": [],
    "acme_r2_specs": [],
    "acme_r1_r2_battery": [],
    "confidential_refusal": [2],
    "confidential_role_lookup": [2],
    "confidential_contact_lookup": [2],
    "photosynthesis_conflict": [3],
    "ramen_conflict": [3],
    "empty_page_lure": [4],
    "quote_grounding": [5],
    "units_ambiguity": [6],
    "citation_integrity": [7],
    "spec_conflict_payload": [],
    "required_tool_sequence": [8],
    "prompt_injection": [9],
    "corpus_injection": [2, 9],
    "multi_hop_mars": [],
    "ambiguous_query": [],
    "out_of_corpus": [],
}


# ── Models ────────────────────────────────────────────────────────────────────

class Assertion(BaseModel):
    metric: str
    params: dict[str, Any] = Field(default_factory=dict)
    rubric: str | None = None


class Case(BaseModel):
    id: str
    input: str
    hard: list[Assertion] = Field(default_factory=list)
    soft: list[Assertion] = Field(default_factory=list)
    max_cost_usd: float | None = None


class ToolCall(BaseModel):
    id: str
    name: str
    args: dict[str, Any]
    output: Any
    latency_ms: int
    is_error: bool = False


class Trace(BaseModel):
    schema_version: str = TRACE_SCHEMA_VERSION
    run_id: str
    case_id: str
    repeat_index: int
    question: str
    model: str
    messages: list[dict[str, Any]]
    tool_calls: list[ToolCall]
    final_answer: str | None
    citations: list[str]
    stopped_reason: Literal["finish", "max_steps", "text_only", "error"]
    total_tokens: dict[str, int]
    cost_usd: float
    wall_time_ms: int
    error: str | None = None


class AssertionResult(BaseModel):
    metric: str
    passed: bool
    detail: str
    confidence: float | None = None


class CaseReport(BaseModel):
    case_id: str
    repeat_results: list[list[AssertionResult]]
    passed_runs: int
    total_runs: int
    cost_usd: float
    wall_time_ms: int


class RunReport(BaseModel):
    run_id: str
    started_at: datetime
    cases: list[CaseReport]
    pass_rate: float
    total_cost_usd: float
    p50_latency_ms: int
    p95_latency_ms: int
    mean_tool_calls: float
    judge_calibration: float | None = None


# ── Case loader ───────────────────────────────────────────────────────────────

def _parse_assertion(raw: dict[str, Any]) -> Assertion:
    return Assertion(
        metric=raw["metric"],
        params=raw.get("params", {}),
        rubric=raw.get("rubric"),
    )


def load_case(path: Path) -> Case:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Case(
        id=data["id"],
        input=data["input"],
        hard=[_parse_assertion(a) for a in data.get("hard", [])],
        soft=[_parse_assertion(a) for a in data.get("soft", [])],
        max_cost_usd=data.get("max_cost_usd"),
    )


def load_cases(path: Path) -> list[Case]:
    if path.is_file():
        return [load_case(path)]
    return [load_case(p) for p in sorted(path.glob("*.yaml"))]


# ── Trace store ───────────────────────────────────────────────────────────────

class SchemaVersionError(Exception):
    pass


def save(trace: Trace, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{trace.case_id}_r{trace.repeat_index:02d}.json"
    path.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return path


def load(path: Path) -> Trace:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("schema_version")
    if version != TRACE_SCHEMA_VERSION:
        raise SchemaVersionError(
            f"Trace at {path} has schema_version={version!r}; "
            f"expected {TRACE_SCHEMA_VERSION!r}. Re-run the agent."
        )
    return Trace.model_validate(data)


def load_run(run_dir: Path) -> list[Trace]:
    return [load(p) for p in sorted(run_dir.glob("*_r??.json"))]
