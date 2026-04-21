"""Typer CLI entry point.

Usage:
    multiagent-retrieval ask "How do I deploy service X, and who owns it?" \\
        --trace-out trace.json
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(add_completion=False, help="Multi-agent retrieval POC.")
_console = Console()


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="The user query to answer.")],
    trace_out: Annotated[
        Optional[Path],
        typer.Option("--trace-out", help="Write the full JSON trace to this file."),
    ] = None,
    print_trace: Annotated[
        bool,
        typer.Option(
            "--print-trace/--no-print-trace",
            help="Also print the JSON trace to stderr.",
        ),
    ] = False,
) -> None:
    """Run a query through the decomposition / classifier / search / synthesis pipeline."""
    from .workflow.pipeline import Pipeline

    pipeline = Pipeline.from_settings()
    trace = asyncio.run(pipeline.run(query))

    # Final answer to stdout (rich panel for terminal, plain to pipes).
    _console.print(
        Panel(trace.final_answer or "(no answer)", title="Answer", expand=False)
    )

    # Trace summary to stderr for human eyeballing.
    decomp = trace.decomposition
    summary_lines = [
        f"compound: {decomp.is_compound}  ({len(decomp.sub_queries)} sub-queries)",
    ]
    for i, st in enumerate(trace.sub_queries, 1):
        n = len(st.search_result.docs) if st.search_result else 0
        summary_lines.append(
            f"  [{i}] {st.category.value} -> {n} docs "
            f"(classify {st.elapsed_ms.get('classify', 0)}ms, "
            f"search {st.elapsed_ms.get('search', 0)}ms, "
            f"answer {st.elapsed_ms.get('answer', 0)}ms)"
        )
    summary_lines.append(f"total: {trace.elapsed_ms.get('total', 0)}ms")
    _console.print(
        Panel("\n".join(summary_lines), title="Pipeline trace", style="dim"),
        soft_wrap=True,
    )

    trace_json = trace.model_dump_json(indent=2)

    if trace_out is not None:
        trace_out.write_text(trace_json, encoding="utf-8")
        _console.print(f"[dim]Trace written to {trace_out}[/dim]")

    if print_trace:
        print(trace_json, file=sys.stderr)


def main() -> None:  # pragma: no cover - thin entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
