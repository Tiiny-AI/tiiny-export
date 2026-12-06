"""Shared run and phase diagnostics for pipelines, backend workers and debug commands."""

from __future__ import annotations

import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from .display import active_display
from .io import write_json
from .logging_utils import capture_output
from .progress import ProgressPrinter


_current_run: ContextVar[RunContext | None] = ContextVar("export_run", default=None)
_progress = ProgressPrinter(__name__)


def _now():
    return datetime.now(timezone.utc).isoformat()


class RunContext:
    def __init__(self, root: Path, request: dict, *, max_concurrent: int = 1):
        self.root = root.resolve()
        self.max_concurrent = max_concurrent
        self._phase_logs: list[Path] = []
        runs = self.root / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{os.getpid()}"
        self.directory = runs / run_id
        self.directory.mkdir()
        latest = self.root / f".latest-{run_id}"
        latest.symlink_to(f"runs/{run_id}", target_is_directory=True)
        latest.replace(self.root / "latest")
        self.component_directory: Path | None = None
        self.document = dict(version=1, status="running", started_at=_now(), request=request, phases=[])
        write_json(self.directory / "request.json", request)
        self.save()

    def save(self):
        write_json(self.directory / "status.json", self.document)

    def notify(self, message, *, terminal: bool = True):
        """Write explicit progress to the current file capture and optionally the terminal."""
        print(message, flush=True)
        if terminal:
            _progress.print(message.replace("[", "\\["))

    def start_phase(self, kind, name, *, artifact_directory=None):
        token = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{kind}_{name}")
        record = dict(phase=kind, name=name, status="running", started_at=_now(),
                      log=f"{len(self.document['phases']) + 1:03d}_{token}.log")
        if artifact_directory is not None:
            record["artifact_directory"] = os.path.relpath(Path(artifact_directory).resolve(), self.root)
        self.document["phases"].append(record)
        alias = self.root / "logs" / token
        alias.parent.mkdir(parents=True, exist_ok=True)
        temporary = alias.with_name(f".{token}-{os.getpid()}")
        temporary.symlink_to(os.path.relpath(self.directory / record['log'], alias.parent))
        temporary.replace(alias.with_name(f"{token}.log"))
        self.save()
        self.notify(f"[{kind}] {name}; log: {self.directory / record['log']}", terminal=active_display() is None)
        return record

    def finish_phase(self, record, *, seconds, error=None):
        record.update(status="failed" if error else "complete", finished_at=_now(), seconds=seconds)
        if error is not None:
            record.update(error_type=type(error).__name__, error=str(error))
        self.save()
        echo = active_display() is None
        if error is not None:
            self.notify(
                f"[{record['phase']}] failed {record['name']}: {error}; log: {self.directory / record['log']}",
                terminal=echo,
            )
        elif record["phase"] == "compile":
            self.notify(f"[compile] completed {record['name']} ({seconds:.1f}s)", terminal=echo)

    @contextmanager
    def phase(self, kind, name, *, artifact_directory=None):
        record = self.start_phase(kind, name, artifact_directory=artifact_directory)
        started = time.monotonic()
        failure = None
        path = self.directory / record["log"]
        parents = (self.directory / "run.log", *self._phase_logs)
        self._phase_logs.append(path)
        try:
            with capture_output(path, mirrors=parents):
                try:
                    if artifact_directory is not None:
                        print(f"Artifacts: {Path(artifact_directory).resolve()}", flush=True)
                    yield record
                except BaseException as error:
                    failure = error
                    traceback.print_exc()
                    raise
                finally:
                    self.finish_phase(record, seconds=time.monotonic() - started, error=failure)
        finally:
            self._phase_logs.pop()

    def relocate(self, previous: Path, published: Path):
        for record in self.document["phases"]:
            if "artifact_directory" in record:
                path = (self.root / record["artifact_directory"]).resolve()
                if path.is_relative_to(previous.resolve()):
                    record["artifact_directory"] = os.path.relpath(published / path.relative_to(previous.resolve()),
                                                                 self.root)
        self.save()


def current_run():
    return _current_run.get()


@contextmanager
def run_context(root, request, *, max_concurrent=1):
    """Nested backend/debug calls reuse the pipeline's one run and resource budget."""
    active = current_run()
    if active is not None:
        yield active
        return
    run = RunContext(Path(root), request, max_concurrent=max_concurrent)
    token = _current_run.set(run)
    try:
        with capture_output(run.directory / "run.log"):
            print(f"Request: {request}", flush=True)
            try:
                yield run
            except BaseException as error:
                run.document.update(status="failed", error_type=type(error).__name__, error=str(error))
                traceback.print_exc()
                display = active_display()
                if display is not None:
                    run.notify(f"Export failed: {error}; log: {run.directory / 'run.log'}", terminal=False)
                    display.show_failure(error, run_log=run.directory / "run.log")
                else:
                    run.notify(f"Export failed: {error}; log: {run.directory / 'run.log'}")
                raise
            else:
                run.document["status"] = "complete"
            finally:
                run.document["finished_at"] = _now()
                run.save()
    finally:
        _current_run.reset(token)


def logged_run(function):
    """Give standalone debug entry points the same run context as the CLI."""
    @wraps(function)
    def run(*, output_dir, **kwargs):
        request = dict(entrypoint=f"{function.__module__}.{function.__name__}", argv=sys.argv,
                       output_dir=os.fspath(output_dir), **kwargs)
        with run_context(output_dir, request, max_concurrent=kwargs.get("max_concurrent", 1)):
            return function(output_dir=output_dir, **kwargs)
    return run


@contextmanager
def phase(kind, name, *, artifact_directory=None):
    run = current_run()
    if run is None:
        yield
    else:
        with run.phase(kind, name, artifact_directory=artifact_directory):
            yield
