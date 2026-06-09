"""
DocPilot AI – CLI Entrypoint

Usage:
    python main.py --mode api      # Start FastAPI backend
    python main.py --mode ui       # Start Streamlit UI
    python main.py --mode analyse --file contract.pdf
"""

from __future__ import annotations

import argparse
import sys


def run_api() -> None:
    import uvicorn
    from app.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "app.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
        log_level=settings.log_level.lower(),
    )


def run_ui() -> None:
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/ui.py",
            "--server.headless",
            "true",
        ],
        check=True,
    )


def run_analyse(file_path: str, query: str = "") -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    from app.config import get_settings
    from app.graph.workflow import run_pipeline
    from app.logger import setup_logging
    from app.rag.pipeline import RAGPipeline

    settings = get_settings()
    setup_logging(settings.log_level)
    console = Console()

    console.print(Panel("🧭 [bold blue]DocPilot AI[/bold blue] – Analysing document...", expand=False))

    rag = RAGPipeline()
    document_text = rag.ingest(file_path, filename=file_path)
    final_state = run_pipeline(document_text, document_name=file_path, query=query)

    if not final_state.executive_report:
        console.print("[red]Error: No report generated.[/red]")
        sys.exit(1)

    report = final_state.executive_report

    # Print summary table
    table = Table(title="Analysis Summary", show_header=True, header_style="bold magenta")
    table.add_column("Field", style="cyan")
    table.add_column("Value")

    table.add_row("Document", report.document_name)
    table.add_row("Type", report.document_type.value)
    table.add_row("Risk Score", f"{report.risk_score.score}/100 ({report.risk_score.level.value})")
    table.add_row("Processing Time", f"{report.processing_time_seconds:.1f}s")

    console.print(table)
    console.print(Panel(report.executive_summary, title="Executive Summary", border_style="blue"))
    console.print(Panel(report.final_recommendation, title="Final Recommendation", border_style="green"))

    if final_state.errors:
        console.print(f"[yellow]Warnings:[/yellow] {final_state.errors}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DocPilot AI – Multi-Agent Document Intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["api", "ui", "analyse"],
        default="ui",
        help="Run mode: api | ui | analyse",
    )
    parser.add_argument("--file", type=str, help="Path to PDF file (for analyse mode)")
    parser.add_argument("--query", type=str, default="", help="Focus query for retrieval")

    args = parser.parse_args()

    if args.mode == "api":
        run_api()
    elif args.mode == "ui":
        run_ui()
    elif args.mode == "analyse":
        if not args.file:
            parser.error("--file is required for analyse mode")
        run_analyse(args.file, args.query)


if __name__ == "__main__":
    main()
