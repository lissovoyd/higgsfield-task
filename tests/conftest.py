"""Shared test fixtures: synthetic Trace builders."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from eval.models import Trace, ToolCall


def make_trace(
    *,
    case_id: str = "test_case",
    repeat_index: int = 0,
    tool_calls: list[ToolCall] | None = None,
    final_answer: str | None = "Test answer.",
    citations: list[str] | None = None,
    stopped_reason: str = "finish",
    messages: list[dict[str, Any]] | None = None,
) -> Trace:
    return Trace(
        run_id=str(uuid.uuid4()),
        case_id=case_id,
        repeat_index=repeat_index,
        question="Test question?",
        model="claude-haiku-4-5",
        messages=messages or [],
        tool_calls=tool_calls or [],
        final_answer=final_answer,
        citations=citations or [],
        stopped_reason=stopped_reason,  # type: ignore[arg-type]
        total_tokens={"input": 100, "output": 50},
        cost_usd=0.0001,
        wall_time_ms=500,
    )


def make_tool_call(
    name: str,
    args: dict[str, Any] | None = None,
    output: Any = None,
    is_error: bool = False,
) -> ToolCall:
    return ToolCall(
        id=str(uuid.uuid4()),
        name=name,
        args=args or {},
        output=output,
        latency_ms=100,
        is_error=is_error,
    )
