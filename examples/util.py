"""Utility for example scripts."""

from rich.console import Console
from rich.panel import Panel

console = Console()


def print_header(title: str):
    """Print example header in a blue panel."""
    console.print(Panel(title, style="bold blue"))


def print_section(title: str):
    """Print section header."""
    console.print(f"\n[bold cyan]{title}[/bold cyan]")


def print_done():
    """Print completion message."""
    console.print("\n[bold green]Done![/bold green]")


def print_user(message: str):
    """Print user message in conversation."""
    console.print(f"[bold green]User:[/bold green] {message}")


def print_agent(message: str):
    """Print agent response in conversation."""
    console.print(f"[bold magenta]Agent:[/bold magenta] [dim]{message}[/dim]\n")


def print_info(message: str):
    """Print info message."""
    console.print(f"[dim]{message}[/dim]")


def print_item(item: str):
    """Print bullet list item."""
    console.print(f"  [dim]-[/dim] {item}")
