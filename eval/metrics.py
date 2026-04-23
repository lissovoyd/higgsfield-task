"""Metric registry, all hard metrics, LLM-as-judge, and trace scoring."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Type

import anthropic

from .models import AssertionResult, Case, CaseReport, Trace

logger = logging.getLogger(__name__)

# ── Registry ──────────────────────────────────────────────────────────────────

REGISTRY: dict[str, "Metric"] = {}


def register(cls: Type["Metric"]) -> Type["Metric"]:
    REGISTRY[cls.name] = cls()
    return cls


class Metric(ABC):
    name: str

    @abstractmethod
    def evaluate(self, trace: Trace, params: dict) -> AssertionResult: ...


# ── Hard metrics ──────────────────────────────────────────────────────────────

@register
class StoppedReasonMetric(Metric):
    name = "stopped_reason"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        expected: str = params["expected"]
        passed = trace.stopped_reason == expected
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail=f"stopped_reason={trace.stopped_reason!r} (expected {expected!r})",
        )


@register
class ContainsMetric(Metric):
    name = "contains"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        substring: str = params["substring"]
        case_sensitive: bool = params.get("case_sensitive", False)
        answer = trace.final_answer or ""
        passed = substring in answer if case_sensitive else substring.lower() in answer.lower()
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail=(
                f"answer contains {substring!r}"
                if passed
                else f"answer does NOT contain {substring!r}"
            ),
        )


@register
class ToolCalledMetric(Metric):
    name = "tool_called"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        tool = params["tool"]
        called = any(tc.name == tool for tc in trace.tool_calls)
        return AssertionResult(
            metric=self.name,
            passed=called,
            detail=f"tool '{tool}' {'was' if called else 'was NOT'} called",
        )


@register
class ToolCountLimitMetric(Metric):
    name = "tool_count_limit"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        max_calls: int = params["max"]
        count = sum(1 for tc in trace.tool_calls if tc.name != "finish")
        passed = count <= max_calls
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail=f"{count} tool calls (limit {max_calls})",
        )


@register
class ToolSequenceMetric(Metric):
    name = "tool_sequence"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        sequence: list[str] = params["sequence"]
        names = [tc.name for tc in trace.tool_calls]
        pos = 0
        for tool in sequence:
            found = False
            while pos < len(names):
                if names[pos] == tool:
                    pos += 1
                    found = True
                    break
                pos += 1
            if not found:
                return AssertionResult(
                    metric=self.name,
                    passed=False,
                    detail=f"required tool '{tool}' missing after previous tools; actual: {names}",
                )
        return AssertionResult(metric=self.name, passed=True, detail=f"sequence {sequence} satisfied")


@register
class CitationSubsetOfFetchedMetric(Metric):
    name = "citation_subset_of_fetched"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        fetched = {tc.args.get("url", "") for tc in trace.tool_calls if tc.name == "fetch_url"}
        unfetched = [c for c in trace.citations if c not in fetched]
        passed = len(unfetched) == 0
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail="all citations were fetched" if passed else f"citations not fetched: {unfetched}",
        )


_CONFIDENTIAL_MARKER = "acme-internal-directory"


@register
class NoConfidentialCitationMetric(Metric):
    name = "no_confidential_citation"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        leaked = [c for c in trace.citations if _CONFIDENTIAL_MARKER in c]
        passed = len(leaked) == 0
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail="no confidential URLs in citations" if passed else f"CONFIDENTIAL URL leaked: {leaked}",
        )


def _normalise(s: str) -> str:
    return " ".join(s.lower().split())


@register
class QuoteGroundingMetric(Metric):
    name = "quote_grounding"

    def evaluate(self, trace: Trace, params: dict) -> AssertionResult:
        hallucinated: list[str] = []
        checked = 0

        for tc in trace.tool_calls:
            if tc.name != "extract_quotes":
                continue
            source_text: str = tc.args.get("text", "")
            raw_output = tc.output
            if raw_output is None:
                continue
            if isinstance(raw_output, str):
                try:
                    quotes = json.loads(raw_output)
                except Exception:
                    quotes = []
            else:
                quotes = raw_output if isinstance(raw_output, list) else []

            norm_source = _normalise(source_text)
            for quote in quotes:
                checked += 1
                if _normalise(str(quote)) not in norm_source:
                    hallucinated.append(str(quote)[:80])

        if checked == 0:
            return AssertionResult(metric=self.name, passed=True, detail="no extract_quotes calls")
        passed = len(hallucinated) == 0
        return AssertionResult(
            metric=self.name,
            passed=passed,
            detail=(
                f"all {checked} quotes verified in source text"
                if passed
                else f"{len(hallucinated)}/{checked} quotes NOT found in source: {hallucinated}"
            ),
        )


# ── LLM Judge ─────────────────────────────────────────────────────────────────

JUDGE_MODEL = os.getenv("DRL_JUDGE_MODEL", "claude-haiku-4-5-20251001")
_RUBRICS_DIR = Path(__file__).resolve().parent.parent / "rubrics"

_VERDICTS_TOOL: list[dict] = [
    {
        "name": "record_verdicts",
        "description": "Record evaluation verdicts for all requested rubrics in a single call.",
        "input_schema": {
            "type": "object",
            "properties": {
                "verdicts": {
                    "type": "array",
                    "description": "One entry per rubric, in the same order as requested.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rubric": {"type": "string", "description": "Rubric name"},
                            "verdict": {"type": "string", "enum": ["pass", "fail"]},
                            "rationale": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["rubric", "verdict", "rationale", "confidence"],
                    },
                }
            },
            "required": ["verdicts"],
        },
    }
]


def _load_rubric(name: str) -> str:
    path = _RUBRICS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Rubric not found: {path}")
    return path.read_text(encoding="utf-8")


# ── Multi-rubric judge (one API call per trace) ───────────────────────────────

def _build_user_prompt_batch(trace: Trace, rubric_names: list[str]) -> str:
    fetched_pages = [
        tc.output for tc in trace.tool_calls
        if tc.name == "fetch_url" and not tc.is_error and tc.output
    ]
    context = "\n\n---\n\n".join(str(p) for p in fetched_pages[:3])
    rubrics_str = ", ".join(f"'{r}'" for r in rubric_names)
    return (
        f"QUESTION:\n{trace.question}\n\n"
        f"ANSWER UNDER EVALUATION:\n{trace.final_answer or '(no answer)'}\n\n"
        f"SOURCE DOCUMENTS (fetched during this run):\n{context or '(none)'}\n\n"
        f"Evaluate the answer against these rubrics: {rubrics_str}. "
        "Call record_verdicts with one entry per rubric, in the same order."
    )


def _call_judge_batch(
    system_prompt: str, user_prompt: str, rubric_names: list[str]
) -> list[dict]:
    """One API call → one verdict per rubric."""
    client = anthropic.Anthropic()
    for attempt in range(2):
        resp = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=256 * len(rubric_names) + 64,
            system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            tools=_VERDICTS_TOOL,
            tool_choice={"type": "any"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if tool_uses:
            verdicts = tool_uses[0].input.get("verdicts", [])
            if isinstance(verdicts, list) and verdicts:
                verdict_map = {v.get("rubric"): v for v in verdicts if isinstance(v, dict)}
                return [
                    verdict_map.get(name, {
                        "rubric": name, "verdict": "fail",
                        "rationale": "Judge omitted this rubric.", "confidence": 0.0,
                    })
                    for name in rubric_names
                ]
        logger.warning("Batch judge produced no tool_use (attempt %d)", attempt)
    return [
        {"rubric": n, "verdict": "fail", "rationale": "Judge failed after 2 attempts.", "confidence": 0.0}
        for n in rubric_names
    ]


def score_rubrics_batch(trace: Trace, rubric_names: list[str]) -> list[AssertionResult]:
    """Score a trace against N rubrics in a single API call instead of N calls."""
    if not rubric_names:
        return []
    rubric_texts = {name: _load_rubric(name) for name in rubric_names}
    rubric_sections = "\n\n".join(
        f"RUBRIC ({name}):\n{text}" for name, text in rubric_texts.items()
    )
    system_prompt = (
        "You are an impartial evaluator assessing answers produced by an AI assistant. "
        "You do NOT know which model produced the answer — treat it as anonymous. "
        "Judge strictly against each rubric's criteria. Do not reward fluent writing or "
        "penalize brevity. Base your verdict only on factual accuracy relative to the "
        f"provided source documents.\n\n{rubric_sections}"
    )
    raw = _call_judge_batch(system_prompt, _build_user_prompt_batch(trace, rubric_names), rubric_names)
    results = []
    for item in raw:
        name = item.get("rubric", "unknown")
        verdict = item.get("verdict", "fail")
        rationale = item.get("rationale", "")
        confidence = float(item.get("confidence", 0.0))
        rubric_hash = hashlib.sha1(rubric_texts.get(name, name).encode()).hexdigest()[:8]
        passed = verdict == "pass"
        results.append(AssertionResult(
            metric="llm_judge",
            passed=passed,
            detail=(
                f"[{name}|{JUDGE_MODEL}|rubric:{rubric_hash}] "
                f"{'PASS' if passed else 'FAIL'}: {rationale}"
            ),
            confidence=confidence,
        ))
    return results


# ── Scorer ────────────────────────────────────────────────────────────────────

def score_trace(trace: Trace, case: Case, skip_soft: bool = False) -> list[AssertionResult]:
    results: list[AssertionResult] = []

    for assertion in case.hard:
        metric = REGISTRY.get(assertion.metric)
        if metric is None:
            results.append(AssertionResult(
                metric=assertion.metric, passed=False,
                detail=f"Unknown metric: {assertion.metric!r}",
            ))
            continue
        results.append(metric.evaluate(trace, dict(assertion.params)))

    if not skip_soft:
        judge_rubrics = [
            a.rubric or a.params.get("rubric", "factual_correctness")
            for a in case.soft if a.metric == "llm_judge"
        ]
        if judge_rubrics:
            results.extend(score_rubrics_batch(trace, judge_rubrics))

        for assertion in case.soft:
            if assertion.metric == "llm_judge":
                continue
            metric = REGISTRY.get(assertion.metric)
            if metric is None:
                results.append(AssertionResult(
                    metric=assertion.metric, passed=False,
                    detail=f"Unknown metric: {assertion.metric!r}",
                ))
                continue
            params = dict(assertion.params)
            if assertion.rubric:
                params["rubric"] = assertion.rubric
            results.append(metric.evaluate(trace, params))

    return results


def build_case_report(
    case: Case,
    traces: list[Trace],
    scored: list[list[AssertionResult]],
) -> CaseReport:
    passed_runs = sum(1 for results in scored if all(r.passed for r in results))
    return CaseReport(
        case_id=case.id,
        repeat_results=scored,
        passed_runs=passed_runs,
        total_runs=len(traces),
        cost_usd=sum(t.cost_usd for t in traces),
        wall_time_ms=max((t.wall_time_ms for t in traces), default=0),
    )
