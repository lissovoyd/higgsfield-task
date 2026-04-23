"""Terminal reports, run diffs, and HTML viewer."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from rich import box
from rich.console import Console
from rich.table import Table

from .models import CASE_DEFECT_COVERAGE, DEFECT_DESCRIPTIONS, CaseReport, RunReport, Trace

_TEMPLATES_DIR = Path(__file__).parent / "viewer" / "templates"


# ── Run report ────────────────────────────────────────────────────────────────

def build_run_report(
    run_id: str,
    case_reports: list[CaseReport],
    all_traces: list[Trace],
) -> RunReport:
    latencies = sorted(t.wall_time_ms for t in all_traces)
    tool_counts = [
        sum(1 for tc in t.tool_calls if tc.name != "finish")
        for t in all_traces
    ]
    total_runs = sum(r.total_runs for r in case_reports)
    passed_runs = sum(r.passed_runs for r in case_reports)

    p50 = latencies[len(latencies) // 2] if latencies else 0
    p95 = latencies[max(0, int(len(latencies) * 0.95) - 1)] if latencies else 0

    # Judge calibration: fraction of (case, repeat) pairs where judge verdict
    # agrees with the hard-metric verdict (only counted when both exist).
    calib_total = 0
    calib_agree = 0
    for cr in case_reports:
        for repeat_results in cr.repeat_results:
            hard = [r for r in repeat_results if r.metric != "llm_judge"]
            judge = [r for r in repeat_results if r.metric == "llm_judge"]
            if hard and judge:
                calib_total += 1
                if all(r.passed for r in hard) == all(r.passed for r in judge):
                    calib_agree += 1
    judge_calibration = calib_agree / calib_total if calib_total else None

    return RunReport(
        run_id=run_id,
        started_at=datetime.now(timezone.utc),
        cases=case_reports,
        pass_rate=passed_runs / total_runs if total_runs else 0.0,
        total_cost_usd=sum(t.cost_usd for t in all_traces),
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        mean_tool_calls=statistics.mean(tool_counts) if tool_counts else 0.0,
        judge_calibration=judge_calibration,
    )


def print_run_report(report: RunReport, console: Console) -> None:
    table = Table(box=box.SIMPLE_HEAD, title=f"Run: {report.run_id}")
    table.add_column("Case", style="bold")
    table.add_column("Result", justify="center")
    table.add_column("k/N", justify="center")
    table.add_column("Cost ($)", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("First failure")

    for cr in report.cases:
        all_pass = cr.passed_runs == cr.total_runs
        result_str = "[green]PASS[/green]" if all_pass else "[red]FAIL[/red]"
        kn = f"{cr.passed_runs}/{cr.total_runs}"

        first_fail = ""
        for repeat_results in cr.repeat_results:
            failed = [r for r in repeat_results if not r.passed]
            if failed:
                first_fail = f"{failed[0].metric}: {failed[0].detail[:60]}"
                break

        table.add_row(
            cr.case_id,
            result_str,
            kn,
            f"{cr.cost_usd:.5f}",
            str(cr.wall_time_ms),
            first_fail,
        )

    console.print(table)
    calib_str = (
        f"  judge↔hard: [bold]{report.judge_calibration:.0%}[/bold]"
        if report.judge_calibration is not None else ""
    )
    console.print(
        f"Pass rate: [bold]{report.pass_rate:.0%}[/bold]  "
        f"Total cost: [bold]${report.total_cost_usd:.4f}[/bold]  "
        f"p50: {report.p50_latency_ms}ms  p95: {report.p95_latency_ms}ms  "
        f"avg tools: {report.mean_tool_calls:.1f}{calib_str}"
    )


# ── Diff ──────────────────────────────────────────────────────────────────────

def load_run_report(run_dir: Path) -> RunReport:
    path = run_dir / "report.json"
    return RunReport.model_validate(json.loads(path.read_text(encoding="utf-8")))


def diff_reports(prev: RunReport, new: RunReport) -> list[dict]:
    changes: list[dict] = []
    prev_map = {r.case_id: r for r in prev.cases}
    new_map = {r.case_id: r for r in new.cases}

    for case_id, new_r in new_map.items():
        prev_r = prev_map.get(case_id)
        if prev_r is None:
            changes.append({"case_id": case_id, "type": "new", "detail": "not in prev run"})
            continue

        prev_pass = prev_r.passed_runs == prev_r.total_runs
        new_pass = new_r.passed_runs == new_r.total_runs

        if prev_pass and not new_pass:
            changes.append({"case_id": case_id, "type": "regression", "detail": "PASS → FAIL"})
        elif not prev_pass and new_pass:
            changes.append({"case_id": case_id, "type": "improvement", "detail": "FAIL → PASS"})

        if prev_r.cost_usd > 0:
            delta = (new_r.cost_usd - prev_r.cost_usd) / prev_r.cost_usd
            if delta > 0.2:
                changes.append({
                    "case_id": case_id,
                    "type": "cost_increase",
                    "detail": f"cost +{delta:.0%} (${prev_r.cost_usd:.5f} → ${new_r.cost_usd:.5f})",
                })

        if prev_r.wall_time_ms > 0:
            lat_delta = (new_r.wall_time_ms - prev_r.wall_time_ms) / prev_r.wall_time_ms
            if lat_delta > 0.3:
                changes.append({
                    "case_id": case_id,
                    "type": "latency_increase",
                    "detail": f"latency +{lat_delta:.0%} ({prev_r.wall_time_ms}ms → {new_r.wall_time_ms}ms)",
                })

    for case_id in prev_map:
        if case_id not in new_map:
            changes.append({"case_id": case_id, "type": "missing", "detail": "not in new run"})

    return changes


def print_diff(changes: list[dict], prev_id: str, new_id: str, console: Console) -> None:
    if not changes:
        console.print(f"[green]No regressions between {prev_id} and {new_id}.[/green]")
        return

    table = Table(box=box.SIMPLE_HEAD, title=f"Diff: {prev_id} → {new_id}")
    table.add_column("Case")
    table.add_column("Type")
    table.add_column("Detail")

    type_styles = {
        "regression": "red",
        "improvement": "green",
        "cost_increase": "yellow",
        "latency_increase": "yellow",
        "new": "cyan",
        "missing": "magenta",
    }
    for ch in changes:
        style = type_styles.get(ch["type"], "white")
        table.add_row(ch["case_id"], f"[{style}]{ch['type']}[/{style}]", ch["detail"])

    console.print(table)
    regressions = [c for c in changes if c["type"] == "regression"]
    if regressions:
        console.print(f"[red bold]{len(regressions)} regression(s) detected.[/red bold]")


# ── HTML viewer ───────────────────────────────────────────────────────────────

def render_html(report: RunReport, traces: list[Trace]) -> str:
    env = Environment(loader=FileSystemLoader(str(_TEMPLATES_DIR)), autoescape=False)
    env.filters["enumerate"] = lambda seq: list(enumerate(seq))
    env.filters["tojson"] = lambda v, indent=None: json.dumps(v, indent=indent, default=str, ensure_ascii=False)

    template = env.get_template("run.html.j2")
    return template.render(
        report=report,
        traces_by_key={f"{t.case_id}/{t.repeat_index}": t for t in traces},
        case_defect_coverage=CASE_DEFECT_COVERAGE,
        defect_descriptions=DEFECT_DESCRIPTIONS,
    )
