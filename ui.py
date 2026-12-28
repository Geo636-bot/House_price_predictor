"""Small helpers for showing menus and asking questions in the console."""

from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console(highlight=False)


class GoBack(Exception):
    """The user typed "back"."""


def ask(question, default=""):
    """Ask for some text. Enter gives the default."""
    hint = f" [dim]({escape(default)})[/]" if default else ""
    answer = console.input(f"[bold]{escape(question)}[/]{hint}: ").strip()
    if answer.lower() == "back":
        raise GoBack
    return answer or default


def warn(message):
    console.print(f"  [yellow]{escape(message)}[/]")


def number_text(value):
    """Write 3.0 as "3", and 2.5 as "2.5"."""
    return f"{value:.10g}"


def menu(title, options, leave="Back"):
    """Show numbered options. Returns the chosen position, or None to leave."""
    table = Table(title=title, title_style="bold cyan", title_justify="left")
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Option", style="bold")
    table.add_column("Details", style="dim")
    for number, (name, details) in enumerate(options, start=1):
        table.add_row(str(number), escape(name), escape(details))
    table.add_row("0", leave, "")
    console.print()
    console.print(table)
    while True:
        try:
            answer = ask("Choose a number")
        except GoBack:
            return None
        if answer == "0":
            return None
        if answer.isdecimal() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        warn(f"Please type a number from 0 to {len(options)}.")
