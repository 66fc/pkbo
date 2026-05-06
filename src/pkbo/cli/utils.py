"""CLI helper utilities using Rich for terminal output."""

from typing import Optional

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

console = Console()


def echo_success(message: str) -> None:
    console.print(f"[green]✓[/green] {message}")


def echo_error(message: str) -> None:
    console.print(f"[red]✗[/red] {message}")


def echo_warning(message: str) -> None:
    console.print(f"[yellow]![/yellow] {message}")


def echo_info(message: str) -> None:
    console.print(f"[blue]ℹ[/blue] {message}")


def echo_title(title: str) -> None:
    console.print(f"\n[bold]{title}[/bold]")


def confirm_action(message: str, default: bool = False) -> bool:
    """Ask user for confirmation."""
    from rich.prompt import Confirm

    return Confirm.ask(message, default=default)


def create_progress(description: str = "Processing") -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    )


def display_stats_table(stats: dict) -> None:
    """Display knowledge base statistics as a Rich table."""
    table = Table(title="Knowledge Base Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Notes", str(stats["total_notes"]))
    table.add_row("Total Words", f"{stats['total_words']:,}")
    table.add_row("Notes with Tags", str(stats["notes_with_tags"]))
    table.add_row("Notes with Category", str(stats["notes_with_category"]))
    table.add_row("Notes with Summary", str(stats["notes_with_summary"]))

    if stats["categories"]:
        cat_text = ", ".join(f"{k}: {v}" for k, v in list(stats["categories"].items())[:10])
        table.add_row("Categories (top 10)", cat_text)

    if stats["tags"]:
        tag_text = ", ".join(f"{k}: {v}" for k, v in list(stats["tags"].items())[:10])
        table.add_row("Tags (top 10)", tag_text)

    console.print(table)


def display_search_results(results: list, query: str) -> None:
    """Display semantic search results."""
    console.print(f"\n[bold]Search results for:[/bold] [cyan]{query}[/cyan]\n")

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    for i, result in enumerate(results, 1):
        console.print(f"[bold green]#{i}[/bold green] [cyan]{result['path']}[/cyan]")
        console.print(f"   [dim]Similarity: {result['similarity']:.4f}[/dim]")
        if result.get("snippet"):
            snippet = result["snippet"][:300].replace("\n", " ")
            console.print(f"   {snippet}...")
        console.print()


def display_entry(entry, show_body: bool = False) -> None:
    """Display a single knowledge entry."""
    console.print(f"\n[bold]{entry.title}[/bold]")
    console.print(f"  Path: [cyan]{entry.display_name}[/cyan]")
    if entry.tags:
        console.print(f"  Tags: [yellow]{', '.join(entry.tags)}[/yellow]")
    if entry.category:
        console.print(f"  Category: [magenta]{entry.category}[/magenta]")
    if entry.summary:
        console.print(f"  Summary: {entry.summary}")
    if entry.links:
        console.print(f"  Links: [cyan]{', '.join(entry.links)}[/cyan]")
    console.print(f"  Words: {entry.word_count:,}")
    if show_body:
        console.print(f"\n  {entry.body[:500]}")
