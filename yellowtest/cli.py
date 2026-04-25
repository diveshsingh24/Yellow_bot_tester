"""
Typer-based CLI. Entry point registered in pyproject.toml under
[project.scripts] as `yellowtest`.

Commands:
    generate   Parse a bot JSON into a YAML test plan
    run        (not yet implemented — stubbed)
    report     (not yet implemented — stubbed)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from yellowtest.generate.rules import generate_plan
from yellowtest.generate.writer import dump_plan
from yellowtest.ingest.parse_bot_json import parse

app = typer.Typer(
    help="End-to-end tester for Yellow.ai bots.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def generate(
    bot_json: Annotated[
        Path,
        typer.Option(
            "--bot-json",
            "-b",
            exists=True,
            readable=True,
            help="Path to the yellow.ai bot JSON export.",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            help="Where to write the generated YAML plan.",
        ),
    ] = Path("plans/plan.yaml"),
    augment: Annotated[
        bool,
        typer.Option(
            "--augment/--no-augment",
            help="Call the LLM to paraphrase intent utterances for extra coverage.",
        ),
    ] = False,
    paraphrases: Annotated[
        int,
        typer.Option(
            "--paraphrases",
            "-n",
            min=1,
            max=50,
            help="Paraphrases to request per intent when --augment is on.",
        ),
    ] = 8,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Verbose logging.")
    ] = False,
) -> None:
    """Parse a bot JSON and write a YAML test plan."""
    _configure_logging(verbose)

    console.print(f"[bold]Parsing[/]   [cyan]{bot_json}[/]")
    graph = parse(bot_json)
    console.print(
        f"  parsed [green]{len(graph.journeys)}[/] journeys, "
        f"[green]{len(graph.steps)}[/] steps, "
        f"[green]{len(graph.intents)}[/] intents"
    )

    console.print(f"[bold]Generating[/] test plan (augment=[cyan]{augment}[/])")
    plan = generate_plan(graph, augment=augment, paraphrases_per_intent=paraphrases)

    _print_category_breakdown(plan)

    dest = dump_plan(plan, out)
    console.print(f"[bold green]✓[/] Wrote [cyan]{dest}[/] "
                  f"([green]{len(plan.cases)}[/] cases)")


@app.command()
def run(
    plan: Annotated[Path, typer.Option("--plan", "-p", exists=True)],
    bot_url: Annotated[str, typer.Option("--bot-url", "-u")],
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", min=1, max=16, help="Parallel workers."),
    ] = 4,
    retries: Annotated[
        int, typer.Option("--retries", min=0, max=5, help="Retries per failing test.")
    ] = 2,
    headed: Annotated[
        bool, typer.Option("--headed/--headless", help="Show the browser window.")
    ] = False,
    tag: Annotated[
        str | None,
        typer.Option("--tag", "-t", help="Run only cases containing this tag."),
    ] = None,
) -> None:
    """Run a YAML plan against a live bot URL."""
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "yellowtest/run/test_runner.py",
        "-v",
        f"--plan={plan}",
        f"--bot-url={bot_url}",
        f"-n={workers}",
        f"--reruns={retries}",
    ]
    if headed:
        cmd.append("--headed")
    if tag:
        cmd.extend(["-k", tag])

    console.print(f"[bold]Running[/] plan [cyan]{plan}[/] against [cyan]{bot_url}[/]")
    exit_code = subprocess.call(cmd)
    raise typer.Exit(code=exit_code)


@app.command()
def report(
    run: Annotated[Path, typer.Option("--run", "-r", exists=True)],
) -> None:
    """Build xlsx + html reports from a past run. (Not yet implemented.)"""
    _ = run
    console.print("[yellow]report command is not implemented yet[/]")
    raise typer.Exit(code=1)


# =========================================================================
# Helpers
# =========================================================================


def _print_category_breakdown(plan) -> None:  # type: ignore[no-untyped-def]
    from collections import Counter

    categories = Counter(c.id.split("-")[1] for c in plan.cases)
    table = Table(show_header=True, header_style="bold")
    table.add_column("Category")
    table.add_column("Cases", justify="right")
    for category, count in sorted(categories.items()):
        table.add_row(category, str(count))
    table.add_row("[bold]Total", f"[bold]{len(plan.cases)}")
    console.print(table)


if __name__ == "__main__":
    app()