"""Unified terminal display for export, Craft/HMCC compilation, and packaging.

All terminal progress output flows through a single :class:`PipelineDisplay`
instance while detailed logs remain captured in per-run / per-phase files via
:mod:`tiiny_export.core.diagnostics`.

Supported UI modes:
- ``"auto"`` (default): Rich Live dashboard on interactive TTYs when ``rich`` is
  available and ``NO_COLOR`` / ``TIINY_EXPORT_PLAIN`` are unset; otherwise plain
  timestamped single-line events without ANSI escape sequences.
- ``"rich"``: Force Rich rendering (falls back to plain if ``rich`` is missing).
- ``"plain"``: Force clean, line-oriented plain-text output.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TextIO


UiMode = Literal["auto", "rich", "plain"]

_VALID_UI_MODES: frozenset[str] = frozenset({"auto", "rich", "plain"})
_MARKUP_RE = re.compile(r"\[/?[a-zA-Z0-9_# =.-]+\]")
_ACTIVE_DISPLAY: ContextVar[PipelineDisplay | None] = ContextVar("tiiny_export_display", default=None)
_CONFIGURED_UI_MODE: UiMode = "auto"

_TERMINAL_FD: int | None = None
_TERMINAL_STREAM: TextIO | None = None
_TERMINAL_IS_TTY: bool = False


def _init_terminal_stream() -> None:
    global _TERMINAL_FD, _TERMINAL_STREAM, _TERMINAL_IS_TTY
    if _TERMINAL_STREAM is not None:
        return
    try:
        fd = os.dup(2)
        _TERMINAL_FD = fd
        _TERMINAL_IS_TTY = os.isatty(fd)
        _TERMINAL_STREAM = os.fdopen(fd, "w", encoding="utf-8", errors="replace", closefd=True)
    except OSError:
        _TERMINAL_FD = None
        _TERMINAL_IS_TTY = bool(getattr(sys.stderr, "isatty", lambda: False)())
        _TERMINAL_STREAM = sys.stderr


_init_terminal_stream()


def get_terminal_stream() -> TextIO:
    """Return the duplicated terminal stderr stream unaffected by ``capture_output``."""
    _init_terminal_stream()
    assert _TERMINAL_STREAM is not None
    return _TERMINAL_STREAM


def terminal_is_tty() -> bool:
    """Return True if the captured terminal file descriptor is an interactive TTY."""
    _init_terminal_stream()
    return _TERMINAL_IS_TTY


def set_ui_mode(mode: str) -> None:
    """Configure the process-wide default UI mode (``auto``, ``rich``, or ``plain``)."""
    global _CONFIGURED_UI_MODE
    if mode not in _VALID_UI_MODES:
        raise ValueError(f"Unsupported UI mode: {mode!r} (expected one of auto, rich, plain)")
    _CONFIGURED_UI_MODE = mode  # type: ignore[assignment]


def get_ui_mode() -> UiMode:
    """Return the configured default UI mode (honoring ``TIINY_EXPORT_UI`` if unset)."""
    env_mode = os.environ.get("TIINY_EXPORT_UI", "").strip().lower()
    if _CONFIGURED_UI_MODE == "auto" and env_mode in _VALID_UI_MODES:
        return env_mode  # type: ignore[return-value]
    return _CONFIGURED_UI_MODE


def resolve_rich_enabled(mode: UiMode | None = None, *, is_tty: bool | None = None) -> bool:
    """Determine whether Rich terminal rendering should be enabled for *mode*."""
    selected = get_ui_mode() if mode is None else mode
    if selected == "plain":
        return False
    try:
        import rich  # noqa: F401
    except ImportError:
        return False
    if selected == "rich":
        return True
    if os.environ.get("TIINY_EXPORT_PLAIN", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if "NO_COLOR" in os.environ:
        return False
    return terminal_is_tty() if is_tty is None else is_tty


def fmt_elapsed(seconds: float) -> str:
    """Format *seconds* into a concise human-friendly elapsed string."""
    if seconds < 0:
        seconds = 0.0
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def strip_markup(text: str) -> str:
    """Remove simple Rich markup tags for plain-text output."""
    cleaned = text.replace("\\[", "\x00LBRACKET\x00")
    cleaned = _MARKUP_RE.sub("", cleaned)
    return cleaned.replace("\x00LBRACKET\x00", "[")


def format_step_label(name: str) -> str:
    """Turn internal post-step function names into readable labels."""
    labels = {
        "_copy_runtime_assets": "Copy runtime assets",
        "_write_config": "Write config.json",
        "_write_artifact_manifest": "Write artifact manifest",
    }
    if name in labels:
        return labels[name]
    cleaned = name.lstrip("_").replace("_", " ").strip()
    return cleaned[:1].upper() + cleaned[1:] if cleaned else name


_WORKER_NOISE_PREFIX = "Compile worker pid="
_CRAFT_LOG_RE = re.compile(r"(?:\[\d{2}:\d{2}:\d{2}\]\s+)?\[craft:(?:compile|pack)\]\s+(.+)")


def read_log_tail(log_path: str | Path | None, *, max_lines: int = 12) -> list[str]:
    """Return the last *max_lines* non-empty lines from *log_path*, ignoring I/O errors."""
    if not log_path:
        return []
    path = Path(log_path)
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = [
        line.rstrip()
        for line in raw.splitlines()
        if line.strip() and not line.lstrip().startswith(_WORKER_NOISE_PREFIX)
    ]
    return lines[-max_lines:]


def read_live_activity(log_path: str | Path | None) -> str | None:
    """Read the most recent meaningful step from a running worker log (O(1) tail seek)."""
    if not log_path:
        return None
    path = Path(log_path)
    try:
        size = path.stat().st_size
        if size <= 0:
            return None
        with path.open("rb") as stream:
            if size > 2048:
                stream.seek(size - 2048)
            chunk = stream.read(2048).decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(chunk.splitlines()):
        stripped = line.strip()
        if not stripped or stripped.startswith(_WORKER_NOISE_PREFIX):
            continue
        craft_match = _CRAFT_LOG_RE.search(stripped)
        if craft_match:
            return craft_match.group(1)[:60]
    return None


@dataclass
class TaskRecord:
    """Tracked state for one compilation or packaging background task."""

    task_id: str
    label: str
    kind: str  # "craft" | "pack"
    group: str | None = None
    status: str = "queued"  # "queued" | "running" | "done" | "failed" | "cancelled"
    queued_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    pid: int | None = None
    log_path: str | None = None
    error: str | None = None
    detail: str | None = None

    def elapsed(self, now: float | None = None) -> float | None:
        if self.started_at is None:
            return None
        end = self.finished_at if self.finished_at is not None else (time.monotonic() if now is None else now)
        return max(0.0, end - self.started_at)


@dataclass
class _StageAnnotation:
    outcome: str = "done"  # "done" | "queued" | "reused" | "skipped" | "failed"
    detail: str | None = None


class PipelineDisplay:
    """Single owner of terminal progress rendering for an export pipeline run."""

    def __init__(
        self,
        *,
        mode: UiMode | None = None,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        backend: str = "craft",
        max_concurrent: int = 0,
        output_dir: str | None = None,
        run_dir: str | None = None,
    ) -> None:
        self._stream = get_terminal_stream() if stream is None else stream
        self._is_tty = terminal_is_tty() if is_tty is None else is_tty
        self._use_rich = resolve_rich_enabled(mode, is_tty=self._is_tty)
        self._backend = backend
        self._max_concurrent = max_concurrent
        self._output_dir = output_dir
        self._run_dir = run_dir
        self._lock = threading.RLock()
        self._console: Any = None
        if self._use_rich:
            from rich.console import Console

            self._console = Console(file=self._stream, force_terminal=True, highlight=False)

        self._live: Any = None
        self._board_started_at: float | None = None
        self._last_refresh_at: float = 0.0
        self._tasks: dict[str, TaskRecord] = {}
        self._task_order: list[str] = []
        self._stage_annotations: dict[str, _StageAnnotation] = {}
        self._reused_stages: list[str] = []
        self._current_stage: str | None = None

    @property
    def use_rich(self) -> bool:
        return self._use_rich

    @property
    def is_board_active(self) -> bool:
        return self._live is not None

    @property
    def tasks(self) -> tuple[TaskRecord, ...]:
        with self._lock:
            return tuple(self._tasks[tid] for tid in self._task_order)

    def _timestamp(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _emit_plain(self, line: str) -> None:
        self._stream.write(line + "\n")
        self._stream.flush()

    def _plain_prefix(self, tag: str) -> str:
        return f"[{self._timestamp()}] [{tag:<7}]"

    def write_line(self, rich_text: str, *, plain_text: str | None = None) -> None:
        """Emit a single terminal line safely, even if a Rich Live board is active."""
        with self._lock:
            if self._use_rich and self._console is not None:
                target = self._live.console if self._live is not None else self._console
                target.print(rich_text)
            else:
                text = strip_markup(rich_text) if plain_text is None else plain_text
                self._emit_plain(text)

    def write_rule(self, title: str) -> None:
        """Emit a section rule."""
        with self._lock:
            if self._use_rich and self._console is not None:
                target = self._live.console if self._live is not None else self._console
                target.rule(f"[bold]{title}[/bold]")
            else:
                self._emit_plain(f"=== {title} ===")

    # -- Header / Summary ---------------------------------------------------

    def show_header(self, title: str) -> None:
        """Print run metadata once at the start of the pipeline."""
        with self._lock:
            concurrency = "unlimited" if self._max_concurrent == 0 else str(self._max_concurrent)
            meta = f"backend={self._backend}  concurrency={concurrency}"
            if self._use_rich and self._console is not None:
                self._console.print(f"  [dim]{meta}[/dim]")
                if self._output_dir:
                    self._console.print(f"  [dim]output : {self._output_dir}[/dim]")
                if self._run_dir:
                    self._console.print(f"  [dim]logs   : {self._run_dir}[/dim]")
                self._console.print("")
            else:
                self._emit_plain(f"{self._plain_prefix('info')} {title} ({meta})")
                if self._output_dir:
                    self._emit_plain(f"{self._plain_prefix('info')} output: {self._output_dir}")
                if self._run_dir:
                    self._emit_plain(f"{self._plain_prefix('info')} logs:   {self._run_dir}")

    def show_phase_header(self, index: int, title: str) -> None:
        with self._lock:
            if self._use_rich and self._console is not None:
                self._console.print(f"[bold]Phase {index} · {title}[/bold]")
            else:
                self._emit_plain(f"[{self._timestamp()}] --- Phase {index}: {title} ---")

    # -- Phase 1: Prepare / Export stages -----------------------------------

    def annotate_stage(self, stage_name: str, *, outcome: str, detail: str | None = None) -> None:
        """Record a semantic outcome for the active stage (e.g. ``queued``, ``reused``)."""
        with self._lock:
            self._stage_annotations[stage_name] = _StageAnnotation(outcome=outcome, detail=detail)
            if outcome == "reused" and stage_name not in self._reused_stages:
                self._reused_stages.append(stage_name)

    def stage_skipped(self, stage_name: str) -> None:
        self.write_line(
            f"  [dim]⊘ {stage_name} (skipped)[/dim]",
            plain_text=f"{self._plain_prefix('prepare')} skip  {stage_name}",
        )

    def stage_start(self, index: int, total: int, stage_name: str) -> None:
        with self._lock:
            self._current_stage = stage_name
            self._stage_annotations.pop(stage_name, None)
        self.write_line(
            f"  [bold cyan]▶[/bold cyan] [{index}/{total}] {stage_name} ...",
            plain_text=f"{self._plain_prefix('prepare')} start [{index}/{total}] {stage_name}",
        )

    def stage_finish(self, index: int, total: int, stage_name: str, elapsed: float) -> None:
        with self._lock:
            annotation = self._stage_annotations.pop(stage_name, None)
            self._current_stage = None
        outcome = annotation.outcome if annotation is not None else "done"
        detail = annotation.detail if annotation is not None else None
        suffix = f" · {detail}" if detail else ""
        dur = fmt_elapsed(elapsed)
        prefix = self._plain_prefix("prepare")
        if outcome == "reused":
            self.write_line(
                f"  [bold green]↺[/bold green] [{index}/{total}] {stage_name} [dim]reused{suffix}[/dim] ({dur})",
                plain_text=f"{prefix} reuse [{index}/{total}] {stage_name}{suffix} ({dur})",
            )
        elif outcome == "queued":
            msg = detail or "queued"
            self.write_line(
                f"  [bold blue]↳[/bold blue] [{index}/{total}] {stage_name} [cyan]{msg}[/cyan] ({dur})",
                plain_text=f"{prefix} queue [{index}/{total}] {stage_name}: {msg} ({dur})",
            )
        else:
            self.write_line(
                f"  [bold green]✓[/bold green] [{index}/{total}] {stage_name}{suffix} ({dur})",
                plain_text=f"{prefix} done  [{index}/{total}] {stage_name}{suffix} ({dur})",
            )

    def stage_failed(self, stage_name: str, *, log_path: str | None = None) -> None:
        with self._lock:
            self._current_stage = None
        ref = f" (log: {log_path})" if log_path else ""
        self.write_line(
            f"  [bold red]✗[/bold red] {stage_name} failed{ref}",
            plain_text=f"{self._plain_prefix('prepare')} FAIL  {stage_name}{ref}",
        )

    # -- Phase 2: Unified Compile & Materialize task tracking ---------------

    def register_task(
        self,
        task_id: str,
        label: str,
        *,
        kind: str,
        group: str | None = None,
        log_path: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Register a task in the compile/pack board as ``queued``."""
        with self._lock:
            existing = self._tasks.get(task_id)
            if existing is None:
                self._tasks[task_id] = TaskRecord(
                    task_id=task_id,
                    label=label,
                    kind=kind,
                    group=group,
                    status="queued",
                    log_path=log_path,
                    detail=detail,
                )
                self._task_order.append(task_id)
            else:
                if log_path:
                    existing.log_path = log_path
                if detail:
                    existing.detail = detail
            self._refresh_locked(force=False)

    def start_task(
        self,
        task_id: str,
        *,
        label: str | None = None,
        kind: str = "craft",
        group: str | None = None,
        pid: int | None = None,
        log_path: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Mark a task as ``running`` (registering it first if needed)."""
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                rec = TaskRecord(
                    task_id=task_id,
                    label=label or task_id,
                    kind=kind,
                    group=group,
                )
                self._tasks[task_id] = rec
                self._task_order.append(task_id)
            rec.status = "running"
            rec.started_at = time.monotonic()
            if pid is not None:
                rec.pid = pid
            if log_path is not None:
                rec.log_path = log_path
            if detail is not None:
                rec.detail = detail
            if not self._use_rich:
                pid_tag = f", pid={rec.pid}" if rec.pid else ""
                tag = "pack" if rec.kind == "pack" else "compile"
                self._emit_plain(f"{self._plain_prefix(tag)} start {rec.label} ({rec.kind}{pid_tag})")
            else:
                self._refresh_locked(force=True)

    def finish_task(
        self,
        task_id: str,
        *,
        ok: bool = True,
        error: str | None = None,
        log_path: str | None = None,
        elapsed: float | None = None,
        detail: str | None = None,
    ) -> None:
        """Mark a task as ``done`` or ``failed``."""
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                rec = TaskRecord(task_id=task_id, label=task_id, kind="craft")
                self._tasks[task_id] = rec
                self._task_order.append(task_id)
            now = time.monotonic()
            if rec.started_at is None:
                rec.started_at = now - (elapsed or 0.0)
            rec.finished_at = rec.started_at + elapsed if elapsed is not None else now
            rec.status = "done" if ok else "failed"
            if error is not None:
                rec.error = error
            if log_path is not None:
                rec.log_path = log_path
            if detail is not None:
                rec.detail = detail
            dur = fmt_elapsed(rec.elapsed(now) or 0.0)
            if not self._use_rich:
                done_count = sum(1 for t in self._tasks.values() if t.status in {"done", "failed"})
                total_count = len(self._tasks)
                tag = "pack" if rec.kind == "pack" else "compile"
                if ok:
                    info_suffix = f" · {rec.detail}" if rec.detail else ""
                    self._emit_plain(
                        f"{self._plain_prefix(tag)} done  {rec.label} ({dur}) [{done_count}/{total_count}]{info_suffix}"
                    )
                else:
                    log_ref = f"; log: {rec.log_path}" if rec.log_path else ""
                    err_ref = f" — {rec.error}" if rec.error else ""
                    self._emit_plain(f"{self._plain_prefix(tag)} FAIL  {rec.label} ({dur}){err_ref}{log_ref}")
            else:
                if not ok and self._console is not None:
                    target = self._live.console if self._live is not None else self._console
                    log_ref = f" · log: {rec.log_path}" if rec.log_path else ""
                    err_ref = f" — {rec.error}" if rec.error else ""
                    escaped_err = err_ref.replace("[", "\\[")
                    escaped_log = log_ref.replace("[", "\\[")
                    target.print(
                        f"  [bold red]✗ FAIL[/bold red] \\[{rec.kind}] {rec.label} ({dur})"
                        f"{escaped_err}[dim]{escaped_log}[/dim]"
                    )
                self._refresh_locked(force=True)

    def show_interrupted(self, reason: str = "Interrupted") -> None:
        self.write_line(
            f"  [bold yellow]⚠ {reason} — stopping all running tasks ...[/bold yellow]",
            plain_text=f"{self._plain_prefix('error')} {reason} — stopping all running tasks ...",
        )

    def cancel_task(self, task_id: str, *, detail: str | None = None) -> None:
        """Mark one queued or running task as cancelled (e.g. pack skipped after compile failure)."""
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is not None and rec.status in {"queued", "running"}:
                rec.status = "cancelled"
                if detail is not None:
                    rec.detail = detail
                if rec.started_at is not None and rec.finished_at is None:
                    rec.finished_at = time.monotonic()
            self._refresh_locked(force=True)

    def cancel_pending_tasks(self) -> None:
        with self._lock:
            for rec in self._tasks.values():
                if rec.status in {"queued", "running"}:
                    rec.status = "cancelled"
                    if rec.started_at is not None and rec.finished_at is None:
                        rec.finished_at = time.monotonic()
            self._refresh_locked(force=True)

    def refresh(self) -> None:
        """Refresh the live Rich board if active (throttled to ~4 Hz)."""
        with self._lock:
            self._refresh_locked(force=False)

    def _refresh_locked(self, *, force: bool) -> None:
        if self._live is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_refresh_at) < 0.25:
            return
        self._last_refresh_at = now
        self._live.update(self._build_board_renderable())

    def _build_board_renderable(self) -> Any:
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        now = time.monotonic()
        records = [self._tasks[tid] for tid in self._task_order]
        total = len(records)
        done = sum(1 for r in records if r.status == "done")
        running = [r for r in records if r.status == "running"]
        failed = [r for r in records if r.status == "failed"]
        queued = [r for r in records if r.status == "queued"]
        cancelled = [r for r in records if r.status == "cancelled"]
        completed = [r for r in records if r.status == "done"]

        board_elapsed = fmt_elapsed(now - self._board_started_at) if self._board_started_at is not None else "0.0s"
        bar_width = 20
        filled = int(bar_width * (done + len(failed)) / total) if total else 0
        bar = "━" * filled + "─" * (bar_width - filled)
        slot_str = (
            f"slots {len(running)}/{self._max_concurrent}"
            if self._max_concurrent > 0
            else f"active {len(running)}"
        )

        header = Text()
        header.append("  ")
        header.append(bar, style="green" if not failed else "red")
        header.append(f"  {done}/{total} done", style="bold")
        if running:
            header.append(f" · {len(running)} running", style="yellow")
        if queued:
            header.append(f" · {len(queued)} queued", style="dim")
        if failed:
            header.append(f" · {len(failed)} failed", style="bold red")
        header.append(f"  ({slot_str})  ", style="dim")
        header.append(board_elapsed, style="cyan")

        table = Table(show_header=True, header_style="bold dim", box=None, pad_edge=False, padding=(0, 2))
        table.add_column("Task", style="cyan", min_width=28, no_wrap=True)
        table.add_column("Kind", justify="left", style="dim", min_width=6)
        table.add_column("Status", justify="left", min_width=12)
        table.add_column("Elapsed", justify="right", min_width=8)
        table.add_column("Info", style="dim", no_wrap=True)

        term_height = getattr(getattr(self._console, "size", None), "height", 30) or 30
        max_rows = max(8, min(20, term_height - 10))

        # Prioritize failed -> running -> most recent completed -> next queued -> cancelled.
        selected: list[TaskRecord] = []
        selected.extend(failed)
        selected.extend(running)
        remaining_slots = max(0, max_rows - len(selected))

        recent_done_budget = min(len(completed), max(2, remaining_slots // 2)) if remaining_slots else 0
        recent_done = completed[-recent_done_budget:] if recent_done_budget else []
        remaining_slots = max(0, remaining_slots - len(recent_done))
        shown_queued = queued[:remaining_slots]
        remaining_slots = max(0, remaining_slots - len(shown_queued))
        shown_cancelled = cancelled[:remaining_slots]

        shown_ids = {r.task_id for r in (*selected, *recent_done, *shown_queued, *shown_cancelled)}
        ordered_visible = [r for r in records if r.task_id in shown_ids]

        kind_labels = {"craft": "craft", "pack": "pack"}
        for rec in ordered_visible:
            if rec.status == "done":
                status_text = Text("✓ done", style="green")
            elif rec.status == "running":
                status_text = Text("⟳ running", style="yellow")
            elif rec.status == "failed":
                status_text = Text("✗ failed", style="bold red")
            elif rec.status == "cancelled":
                status_text = Text("⊘ cancelled", style="dim")
            else:
                status_text = Text("· queued", style="dim")
            dur = rec.elapsed(now)
            elapsed_str = fmt_elapsed(dur) if dur is not None else "-"
            info = ""
            if rec.status == "failed" and rec.error:
                info = rec.error[:60]
            elif rec.status == "running":
                info = read_live_activity(rec.log_path) or rec.detail or (f"pid {rec.pid}" if rec.pid else "")
            elif rec.detail:
                info = rec.detail
            table.add_row(rec.label, kind_labels.get(rec.kind, rec.kind), status_text, elapsed_str, info)

        hidden_done = len(completed) - len(recent_done)
        hidden_queued = len(queued) - len(shown_queued)
        hidden_cancelled = len(cancelled) - len(shown_cancelled)
        folded_parts: list[str] = []
        if hidden_done > 0:
            folded_parts.append(f"+{hidden_done} completed")
        if hidden_queued > 0:
            folded_parts.append(f"+{hidden_queued} queued")
        if hidden_cancelled > 0:
            folded_parts.append(f"+{hidden_cancelled} cancelled")
        if folded_parts:
            table.add_row(Text(f"… {', '.join(folded_parts)}", style="dim"), "", "", "", "")

        if not records:
            table.add_row(Text("(no pending tasks)", style="dim"), "", "", "", "")

        return Group(header, table)

    @contextmanager
    def compile_board(self):
        """Manage the live Rich dashboard during the compile/materialize wait phase."""
        if self._live is not None:
            # Nested caller reuses the outer board seamlessly.
            yield self
            return
        with self._lock:
            self._board_started_at = time.monotonic()
            self._last_refresh_at = 0.0
            has_tasks = bool(self._tasks)
        if not self._use_rich or self._console is None or not has_tasks:
            try:
                yield self
            finally:
                with self._lock:
                    self._board_started_at = None
            return

        from rich.live import Live

        with Live(
            self._build_board_renderable(),
            console=self._console,
            refresh_per_second=4,
            transient=False,
        ) as live:
            with self._lock:
                self._live = live
            try:
                yield self
            finally:
                with self._lock:
                    live.update(self._build_board_renderable())
                    self._live = None
                    self._board_started_at = None

    def show_compile_summary(self, elapsed: float) -> None:
        with self._lock:
            records = list(self._tasks.values())
            craft_done = sum(1 for r in records if r.kind == "craft" and r.status == "done")
            pack_done = sum(1 for r in records if r.kind == "pack" and r.status == "done")
            reused = len(self._reused_stages)
        if not records:
            if reused:
                self.write_line(
                    f"  [bold green]↺[/bold green] All stages reused from cache ({reused} reused)",
                    plain_text=f"{self._plain_prefix('compile')} skip  all reused ({reused} reused)",
                )
            else:
                self.write_line(
                    "  [dim]✓ No compilation tasks queued[/dim]",
                    plain_text=f"{self._plain_prefix('compile')} none  no compilation tasks queued",
                )
            return
        parts: list[str] = []
        if craft_done:
            parts.append(f"{craft_done} craft")
        if pack_done:
            parts.append(f"{pack_done} packed")
        if reused:
            parts.append(f"{reused} reused")
        detail = f" ({', '.join(parts)})" if parts else ""
        self.write_line(
            f"  [bold green]✓[/bold green] Compilation & packaging finished{detail} ({fmt_elapsed(elapsed)})",
            plain_text=f"{self._plain_prefix('compile')} done  all finished{detail} ({fmt_elapsed(elapsed)})",
        )

    # -- Phase 3: Post-processing -------------------------------------------

    def post_step_done(self, index: int, total: int, step_name: str, elapsed: float) -> None:
        label = format_step_label(step_name)
        self.write_line(
            f"  [green]✓[/green] [{index}/{total}] {label} ({fmt_elapsed(elapsed)})",
            plain_text=f"{self._plain_prefix('package')} done  [{index}/{total}] {label} ({fmt_elapsed(elapsed)})",
        )

    # -- Failure diagnostics ------------------------------------------------

    def show_failure(
        self,
        error: BaseException,
        *,
        run_log: str | Path | None = None,
    ) -> None:
        """Render a focused failure summary with exact log paths and tail lines."""
        with self._lock:
            failed_tasks = [self._tasks[tid] for tid in self._task_order if self._tasks[tid].status == "failed"]

        self.write_line("")
        self.write_line(
            f"  [bold red]✗ Export failed:[/bold red] {error}",
            plain_text=f"{self._plain_prefix('error')} Export failed: {error}",
        )
        seen_logs: set[str] = set()
        for rec in failed_tasks:
            log_ref = f" · log: {rec.log_path}" if rec.log_path else ""
            self.write_line(
                f"    [red]•[/red] [{rec.kind}] {rec.label}{log_ref}",
                plain_text=f"    - [{rec.kind}] {rec.label}{log_ref}",
            )
            if rec.log_path and rec.log_path not in seen_logs:
                seen_logs.add(rec.log_path)
                tail = read_log_tail(rec.log_path, max_lines=10)
                if tail:
                    self.write_line("      [dim]--- log tail ---[/dim]", plain_text="      --- log tail ---")
                    for line in tail:
                        escaped = line.replace("[", "\\[")
                        self.write_line(f"      [dim]{escaped}[/dim]", plain_text=f"      {line}")
        if run_log:
            run_log_str = str(run_log)
            self.write_line(
                f"  [dim]Run log: {run_log_str}[/dim]",
                plain_text=f"  Run log: {run_log_str}",
            )
            if not seen_logs:
                tail = read_log_tail(run_log_str, max_lines=10)
                if tail:
                    self.write_line("  [dim]--- log tail ---[/dim]", plain_text="  --- log tail ---")
                    for line in tail:
                        escaped = line.replace("[", "\\[")
                        self.write_line(f"  [dim]{escaped}[/dim]", plain_text=f"  {line}")


def active_display() -> PipelineDisplay | None:
    """Return the active :class:`PipelineDisplay` for the current execution context."""
    return _ACTIVE_DISPLAY.get()


@contextmanager
def use_display(display: PipelineDisplay):
    """Install *display* as the active display for the duration of the block."""
    token = _ACTIVE_DISPLAY.set(display)
    try:
        yield display
    finally:
        _ACTIVE_DISPLAY.reset(token)
