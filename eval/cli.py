"""CLI entry point: drl-eval run / rescore / diff / view"""

from __future__ import annotations

import asyncio
import logging
import webbrowser
from collections import defaultdict
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

from .metrics import build_case_report, score_trace
from .models import Case, load_cases, load_run
from .report import build_run_report, diff_reports, load_run_report, print_diff, print_run_report, render_html
from .runner import run_suite

app = typer.Typer(help="Deep Research Lite evaluation framework", add_completion=False)
console = Console()
RUNS_DIR = Path("runs")

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# ── Shared helper ─────────────────────────────────────────────────────────────

def _score_and_report(
    run_id: str,
    cases: list[Case],
    traces,
    skip_soft: bool = False,
) -> None:
    trace_by_case: dict[str, list] = defaultdict(list)
    for t in traces:
        trace_by_case[t.case_id].append(t)

    case_reports = []
    for case in cases:
        case_traces = sorted(trace_by_case.get(case.id, []), key=lambda t: t.repeat_index)
        if not case_traces:
            console.print(f"[yellow]No traces found for case {case.id!r}[/yellow]")
            continue
        scored = [score_trace(t, case, skip_soft=skip_soft) for t in case_traces]
        case_reports.append(build_case_report(case, case_traces, scored))

    report = build_run_report(run_id, case_reports, list(traces))
    print_run_report(report, console)

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    html_path = run_dir / "report.html"
    html_path.write_text(render_html(report, list(traces)), encoding="utf-8")
    console.print(f"\n[green]HTML report:[/green] {html_path.resolve()}")


# ── Commands ──────────────────────────────────────────────────────────────────

@app.command()
def run(
    cases_path: Path = typer.Argument(..., help="Path to cases/ dir or a single .yaml file"),
    concurrency: int = typer.Option(2, "--concurrency", "-c", help="Parallel agent calls"),
    repeats: int = typer.Option(1, "--repeats", "-r", help="Runs per case (for flakiness)"),
    budget_usd: float | None = typer.Option(None, "--budget-usd", help="Abort if cost exceeds $N"),
    no_judge: bool = typer.Option(False, "--no-judge", help="Skip LLM-judge assertions"),
) -> None:
    """Run the evaluation suite against the agent."""
    load_dotenv()
    cases = load_cases(cases_path)
    console.print(
        f"Loaded [bold]{len(cases)}[/bold] cases, "
        f"repeats={repeats}, concurrency={concurrency}"
        + (f", budget=${budget_usd}" if budget_usd else "")
    )

    run_id, traces = asyncio.run(
        run_suite(cases, RUNS_DIR, concurrency, repeats, budget_usd)
    )
    console.print(f"\nCollected [bold]{len(traces)}[/bold] traces — run_id={run_id}\n")
    _score_and_report(run_id, cases, traces, skip_soft=no_judge)


@app.command()
def rescore(
    run_dir: Path = typer.Argument(..., help="Path to a runs/<timestamp>/ directory"),
    cases_path: Path = typer.Option(Path("cases"), "--cases", help="Cases directory"),
    no_judge: bool = typer.Option(False, "--no-judge", help="Skip LLM-judge (hard metrics only)"),
) -> None:
    """Re-score cached traces without calling the agent again."""
    load_dotenv()
    traces = load_run(run_dir)
    if not traces:
        console.print(f"[red]No traces found in {run_dir}[/red]")
        raise typer.Exit(1)

    cases = load_cases(cases_path)
    run_id = run_dir.name
    console.print(
        f"Rescoring [bold]{len(traces)}[/bold] traces from {run_id} "
        f"({'hard only' if no_judge else 'hard + judge'})"
    )
    _score_and_report(run_id, cases, traces, skip_soft=no_judge)


@app.command()
def diff(
    prev: Path = typer.Argument(..., help="Previous run directory"),
    new: Path = typer.Argument(..., help="New run directory"),
) -> None:
    """Show regressions and improvements between two runs."""
    prev_report = load_run_report(prev)
    new_report = load_run_report(new)
    changes = diff_reports(prev_report, new_report)
    print_diff(changes, prev_report.run_id, new_report.run_id, console)


@app.command()
def view(
    run_dir: Path = typer.Argument(..., help="Run directory to open"),
) -> None:
    """Open the HTML report for a run in your browser."""
    html_path = run_dir / "report.html"
    if not html_path.exists():
        console.print(f"[red]No report.html in {run_dir}. Run 'rescore' first?[/red]")
        raise typer.Exit(1)
    webbrowser.open(html_path.resolve().as_uri())
    console.print(f"Opened {html_path.resolve()}")


if __name__ == "__main__":
    app()
