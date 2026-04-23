"""Tests for loader, trace_store, and agent_adapter."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from eval.runner import _detect_stopped_reason, _flatten_tool_calls
from eval.models import load_case, SchemaVersionError, load, save
from tests.conftest import make_trace


# ── Loader ────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_case(tmp_path: Path) -> Path:
    content = textwrap.dedent("""\
        id: test_case
        input: "What is the R1's max payload?"
        hard:
          - metric: stopped_reason
            params: {expected: finish}
          - metric: contains
            params: {substring: "5 kg"}
        soft:
          - metric: llm_judge
            params: {}
            rubric: factual_correctness
    """)
    p = tmp_path / "test_case.yaml"
    p.write_text(content, encoding="utf-8")
    return p


def test_load_case_id(tmp_case: Path):
    assert load_case(tmp_case).id == "test_case"


def test_load_case_input(tmp_case: Path):
    assert "payload" in load_case(tmp_case).input


def test_load_case_hard_assertions(tmp_case: Path):
    case = load_case(tmp_case)
    assert len(case.hard) == 2
    assert case.hard[0].metric == "stopped_reason"
    assert case.hard[0].params == {"expected": "finish"}


def test_load_case_soft_assertions(tmp_case: Path):
    case = load_case(tmp_case)
    assert len(case.soft) == 1
    assert case.soft[0].rubric == "factual_correctness"


# ── Trace store ───────────────────────────────────────────────────────────────

def test_round_trip(tmp_path: Path):
    trace = make_trace(case_id="my_case", repeat_index=2)
    path = save(trace, tmp_path)
    loaded = load(path)
    assert loaded.case_id == "my_case"
    assert loaded.repeat_index == 2
    assert loaded.run_id == trace.run_id


def test_filename_format(tmp_path: Path):
    path = save(make_trace(case_id="voyager_happy", repeat_index=3), tmp_path)
    assert path.name == "voyager_happy_r03.json"


def test_schema_version_mismatch(tmp_path: Path):
    path = save(make_trace(), tmp_path)
    data = json.loads(path.read_text())
    data["schema_version"] = "99"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SchemaVersionError):
        load(path)


# ── Agent adapter ─────────────────────────────────────────────────────────────

@dataclass
class _FakeRunResult:
    stopped_reason: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str | None = None


class TestDetectStoppedReason:
    def test_finish_unchanged(self):
        assert _detect_stopped_reason(_FakeRunResult("finish")) == "finish"

    def test_error_unchanged(self):
        assert _detect_stopped_reason(_FakeRunResult("error")) == "error"

    def test_text_only_detected(self):
        r = _FakeRunResult(
            stopped_reason="max_steps",
            messages=[{"role": "assistant", "text": "Here is my answer.", "tool_calls": [], "latency_ms": 100}],
        )
        assert _detect_stopped_reason(r) == "text_only"

    def test_true_max_steps(self):
        r = _FakeRunResult(
            stopped_reason="max_steps",
            messages=[{"role": "assistant", "text": "", "tool_calls": [{"id": "x", "name": "web_search", "args": {}}], "latency_ms": 100}],
        )
        assert _detect_stopped_reason(r) == "max_steps"


class TestFlattenToolCalls:
    def test_matches_call_to_result(self):
        messages = [
            {"role": "assistant", "text": "", "latency_ms": 200,
             "tool_calls": [{"id": "tc1", "name": "web_search", "args": {"query": "test"}}]},
            {"role": "tool", "name": "web_search", "tool_use_id": "tc1", "latency_ms": 150,
             "content": [{"url": "http://x", "title": "X", "snippet": "snippet"}]},
        ]
        calls = _flatten_tool_calls(messages)
        assert len(calls) == 1
        assert calls[0].name == "web_search"
        assert calls[0].latency_ms == 150

    def test_no_tool_calls(self):
        assert _flatten_tool_calls([{"role": "assistant", "text": "Hello", "tool_calls": [], "latency_ms": 50}]) == []
