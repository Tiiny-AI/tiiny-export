"""Terminal-safe progress printer backed by :mod:`tiiny_export.core.display`.

Main entry point for callers is :class:`ProgressPrinter`, which wraps
both a ``logging.Logger`` and the unified terminal display so business logic
never needs ``if console:`` guards and never corrupts an active Rich Live board.
"""

from __future__ import annotations

import logging
from typing import Optional

from tiiny_export.core.display import (
    active_display,
    fmt_elapsed,
    get_terminal_stream,
    resolve_rich_enabled,
    strip_markup,
)


__all__ = ["progress_console", "fmt_elapsed", "ProgressPrinter"]


try:
    from rich.console import Console as _Console

    progress_console: Optional[_Console] = (
        _Console(file=get_terminal_stream(), force_terminal=True, highlight=False)
        if resolve_rich_enabled()
        else None
    )
except (ImportError, OSError):
    progress_console = None


class ProgressPrinter:
    """Combined logger + terminal output routed through :class:`PipelineDisplay`."""

    def __init__(self, name: str) -> None:
        self._log = logging.getLogger(name)
        self._con = progress_console

    # -- combined output ----------------------------------------------------

    def rule(self, title: str, *, log: str | None = None) -> None:
        """Print a horizontal section rule. Optionally log a plain message."""
        if log:
            self._log.info(log)
        display = active_display()
        if display is not None:
            display.write_rule(title)
            return
        if self._con is not None:
            self._con.rule(f"[bold]{title}")
        else:
            stream = get_terminal_stream()
            stream.write(f"=== {title} ===\n")
            stream.flush()

    def print(self, rich_msg: str, *, log: str | None = None) -> None:
        """Print styled text to the terminal. Optionally log a plain message."""
        if log:
            self._log.info(log)
        display = active_display()
        if display is not None:
            display.write_line(rich_msg)
            return
        if self._con is not None:
            self._con.print(rich_msg)
        else:
            stream = get_terminal_stream()
            stream.write(strip_markup(rich_msg) + "\n")
            stream.flush()

    # -- log-only helpers (file logs / detail messages) ---------------------

    def info(self, msg: str, *args: object) -> None:
        self._log.info(msg, *args)

    def warning(self, msg: str, *args: object) -> None:
        self._log.warning(msg, *args)

    def error(self, msg: str, *args: object) -> None:
        self._log.error(msg, *args)
