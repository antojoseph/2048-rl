"""Lightweight Rich-based console for RL training output."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Generator

from rich.console import Console as RichConsole
from rich.table import Table


class ProgressHandle:
    """Handle returned by Console.progress() for updating status."""

    def __init__(self, status: Any) -> None:
        self._status = status

    def update(self, msg: str) -> None:
        self._status.update(msg)


class Console:
    """Standalone console wrapper replacing HUDConsole."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._console = RichConsole()
        self._logger = logger or logging.getLogger(__name__)

    def info(self, msg: str) -> None:
        self._console.print(f"[cyan]{msg}[/cyan]")

    def info_log(self, msg: str) -> None:
        self._logger.info(msg)

    def warning(self, msg: str) -> None:
        self._console.print(f"[yellow]WARNING: {msg}[/yellow]")

    def warning_log(self, msg: str) -> None:
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        self._console.print(f"[red]ERROR: {msg}[/red]")

    def header(self, msg: str) -> None:
        self._console.rule(f"[bold cyan]{msg}[/bold cyan]")

    def section_title(self, msg: str) -> None:
        self._console.print(f"\n[bold yellow]{msg}[/bold yellow]")

    def success(self, msg: str) -> None:
        self._console.print(f"[green]{msg}[/green]")

    def hint(self, msg: str) -> None:
        self._console.print(f"[dim]Hint: {msg}[/dim]")

    def dim_info(self, msg: str, extra: str = "") -> None:
        self._console.print(f"[dim]{msg} {extra}[/dim]")

    def key_value_table(self, data: dict[str, Any]) -> None:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Key", style="cyan")
        table.add_column("Value", style="green")
        for k, v in data.items():
            table.add_row(str(k), str(v))
        self._console.print(table)

    @contextmanager
    def progress(self, description: str = "") -> Generator[ProgressHandle, None, None]:
        with self._console.status(description) as status:
            yield ProgressHandle(status)

    def select(self, prompt: str, choices: list[dict[str, Any]], default: int = 0) -> Any:
        self._console.print(f"\n[bold]{prompt}[/bold]")
        for i, choice in enumerate(choices):
            marker = " [dim](default)[/dim]" if i == default else ""
            self._console.print(f"  {i + 1}. {choice['name']}{marker}")
        while True:
            raw = input(f"Choice [{default + 1}]: ").strip()
            if not raw:
                return choices[default]["value"]
            try:
                idx = int(raw) - 1
                if 0 <= idx < len(choices):
                    return choices[idx]["value"]
            except ValueError:
                pass
            self._console.print("[red]Invalid choice[/red]")

    def confirm(self, prompt: str, default: bool = True) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        raw = input(f"{prompt} {suffix}: ").strip().lower()
        if not raw:
            return default
        return raw in ("y", "yes")


# Module-level convenience instance
hud_console = Console()
