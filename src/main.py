"""CLI entry point for the research agent."""

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from src.agent import ResearchAgent

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research agent — searches the web and saves markdown reports."
    )
    parser.add_argument("query", nargs="?", help="Research question or topic")
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Show tool calls and results"
    )
    args = parser.parse_args()

    query = args.query
    if not query:
        console.print("[bold]Research Agent[/bold] — ask me anything to investigate.\n")
        query = console.input("[cyan]Topic[/cyan]: ").strip()
        if not query:
            console.print("[red]No topic provided.[/red]")
            sys.exit(1)

    def on_event(kind: str, text: str) -> None:
        if not args.verbose:
            return
        if kind == "assistant":
            console.print(Panel(text, title="Assistant", border_style="green"))
        elif kind == "tool_call":
            console.print(Syntax(text, "python", theme="monokai", line_numbers=False))
        elif kind == "tool_result":
            console.print(Panel(text, title="Tool result", border_style="blue"))

    console.print(f"\n[bold]Researching:[/bold] {query}\n")

    try:
        agent = ResearchAgent()
        result = agent.run(query, on_event=on_event)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        sys.exit(1)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)

    console.print(Panel(result, title="Done", border_style="green"))
    console.print("\n[dim]Reports are saved in ./reports/[/dim]")


if __name__ == "__main__":
    main()
