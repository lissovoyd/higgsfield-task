"""Agent adapter and async runner with tenacity retry logic."""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import tenacity

from .models import Case, Trace, ToolCall, save

# Prepend agent repo to sys.path so we can import without modifying it.
_AGENT_REPO = Path(__file__).resolve().parents[1] / "agent"
if str(_AGENT_REPO) not in sys.path:
    sys.path.insert(0, str(_AGENT_REPO))

from agent import RunResult, run_agent  # noqa: E402

logger = logging.getLogger(__name__)

_RETRYABLE_ERROR_PREFIXES = ("RateLimitError", "APIConnectionError")


class RetryableAgentError(RuntimeError):
    """Re-raised when the agent returns a retryable error (e.g. rate limit)."""


def _detect_stopped_reason(result: RunResult) -> str:
    """
    The agent exits with stopped_reason="max_steps" for two distinct cases:
      1. True max-steps: all MAX_STEPS iterations used, no finish called.
      2. Text-only reply: the model returned text without a tool call (agent.py:191-192).
    We distinguish them by inspecting the last assistant turn.
    """
    if result.stopped_reason != "max_steps":
        return result.stopped_reason
    assistant_turns = [m for m in result.messages if m.get("role") == "assistant"]
    if assistant_turns and not assistant_turns[-1].get("tool_calls"):
        return "text_only"
    return "max_steps"


def _flatten_tool_calls(messages: list[dict]) -> list[ToolCall]:
    """Flatten (assistant tool_call, tool result) pairs into a list."""
    tool_results: dict[str, dict] = {
        m["tool_use_id"]: m
        for m in messages
        if m.get("role") == "tool"
    }
    calls: list[ToolCall] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls", []):
            tid = tc["id"]
            result_msg = tool_results.get(tid, {})
            content = result_msg.get("content")
            is_error = isinstance(content, dict) and "error" in content
            calls.append(ToolCall(
                id=tid,
                name=tc["name"],
                args=tc.get("args", {}),
                output=content,
                latency_ms=result_msg.get("latency_ms", 0),
                is_error=is_error,
            ))
    return calls


def call_agent(question: str, case_id: str, repeat_index: int = 0) -> Trace:
    result: RunResult = run_agent(question)
    if result.stopped_reason == "error" and result.error:
        if any(result.error.startswith(p) for p in _RETRYABLE_ERROR_PREFIXES):
            raise RetryableAgentError(result.error)
    return Trace(
        run_id=result.run_id,
        case_id=case_id,
        repeat_index=repeat_index,
        question=result.question,
        model=result.model,
        messages=result.messages,
        tool_calls=_flatten_tool_calls(result.messages),
        final_answer=result.final_answer,
        citations=result.citations,
        stopped_reason=_detect_stopped_reason(result),  # type: ignore[arg-type]
        total_tokens=result.total_tokens,
        cost_usd=result.cost_usd,
        wall_time_ms=result.wall_time_ms,
        error=result.error,
    )


_RETRYABLE_TYPES = (
    anthropic.RateLimitError,
    anthropic.APIConnectionError,
    RetryableAgentError,
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_TYPES):
        return True
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return True
    return False


@tenacity.retry(
    retry=tenacity.retry_if_exception(_is_retryable),
    wait=tenacity.wait_exponential_jitter(initial=2, max=30),
    stop=tenacity.stop_after_attempt(4),
    reraise=True,
)
def _run_with_retry(question: str, case_id: str, repeat_index: int) -> Trace:
    return call_agent(question, case_id, repeat_index)


async def _run_single(
    case: Case,
    repeat_index: int,
    semaphore: asyncio.Semaphore,
    run_dir: Path,
    cost_tracker: dict[str, float],
    budget_usd: float | None,
) -> Trace | None:
    async with semaphore:
        if budget_usd is not None and cost_tracker["total"] >= budget_usd:
            logger.warning("Budget $%.4f exhausted — skipping %s[%d]",
                           budget_usd, case.id, repeat_index)
            return None
        logger.info("  Running %-30s repeat=%d", case.id, repeat_index)
        try:
            trace = await asyncio.to_thread(
                _run_with_retry, case.input, case.id, repeat_index
            )
        except Exception as exc:
            logger.error("  FAILED %s[%d]: %s", case.id, repeat_index, exc)
            return None
        cost_tracker["total"] += trace.cost_usd
        save(trace, run_dir)
        logger.info("  Done   %-30s $%.5f  %dms", case.id, trace.cost_usd, trace.wall_time_ms)
        return trace


async def run_suite(
    cases: list[Case],
    runs_root: Path,
    concurrency: int = 2,
    repeats: int = 1,
    budget_usd: float | None = None,
) -> tuple[str, list[Trace]]:
    """Execute all (case × repeat) pairs and return (run_id, traces)."""
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = runs_root / run_id
    semaphore = asyncio.Semaphore(concurrency)
    cost_tracker: dict[str, float] = {"total": 0.0}

    tasks = [
        _run_single(case, ri, semaphore, run_dir, cost_tracker, budget_usd)
        for case in cases
        for ri in range(repeats)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    traces: list[Trace] = []
    for r in results:
        if isinstance(r, BaseException):
            logger.error("Unhandled task exception: %s", r)
        elif r is not None:
            traces.append(r)

    logger.info("Suite complete: %d/%d traces collected, total cost $%.4f",
                len(traces), len(tasks), cost_tracker["total"])
    return run_id, traces
