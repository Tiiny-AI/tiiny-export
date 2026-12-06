"""Bounded Python worker processes with durable logs, ordered results and cancellation."""

from __future__ import annotations

import importlib
import json
import os
import pickle
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from tiiny_export.core.diagnostics import current_run, phase
from tiiny_export.core.io import write_json


def _function(worker):
    module, name = worker.split(":", 1)
    return getattr(importlib.import_module(module), name)


def start_task(worker: str, kwargs: dict, *, log: Path, requests: Path, result: Path | None = None):
    """Start a fresh Python interpreter with a file request and an isolated process group."""
    requests.mkdir(parents=True, exist_ok=True)
    request = requests / f"{result.stem if result is not None else log.stem}.json"
    write_json(request, dict(worker=worker, kwargs=kwargs, result=str(result) if result is not None else None))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab", buffering=0) as stream:
        return subprocess.Popen(
            [sys.executable, "-m", __name__, str(request)], stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )


def stop_tasks(processes):
    """Terminate worker process groups, including compiler descendants."""
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_tasks(worker: str, tasks: list[dict], *, max_concurrent: int):
    """Execute JSON worker requests and return local results in declaration order."""
    if type(max_concurrent) is not int or max_concurrent < 0:
        raise ValueError("max_concurrent must be a nonnegative integer (0 = unlimited)")
    if max_concurrent == 0:
        max_concurrent = max(1, len(tasks))
    if len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError("compile task names must be unique")
    if max_concurrent == 1 or len(tasks) < 2:
        function = _function(worker)
        results = []
        for task in tasks:
            with phase("compile", task["name"], artifact_directory=task.get("artifact_directory")):
                results.append(function(**task["kwargs"]))
        return results
    diagnostics = current_run()
    if diagnostics is None:
        raise RuntimeError("parallel tasks require an active run context")
    requests = diagnostics.directory / "tasks"
    requests.mkdir(exist_ok=True)
    requests = requests / str(time.time_ns())
    requests.mkdir()
    results = [None] * len(tasks)
    pending, active = iter(enumerate(tasks)), {}
    exhausted = False
    try:
        while active or not exhausted:
            while not exhausted and len(active) < max_concurrent:
                try:
                    index, task = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                record = diagnostics.start_phase(
                    "compile", task["name"], artifact_directory=task.get("artifact_directory"),
                )
                request = requests / f"{index:03d}_{task['name']}.json"
                output = request.with_suffix(".pickle")
                log = diagnostics.directory / record["log"]
                process = start_task(worker, task["kwargs"], log=log, requests=requests, result=output)
                record["pid"] = process.pid
                diagnostics.save()
                active[process] = (index, record, output, time.monotonic())
            for process, (index, record, output, started) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                error = None
                try:
                    if code:
                        raise RuntimeError(
                            f"{tasks[index]['name']} compile worker exited with {code}; "
                            f"see {diagnostics.directory / record['log']}"
                        )
                    # This file is produced by our own local compiler worker.
                    with output.open("rb") as stream:
                        results[index] = pickle.load(stream)
                except BaseException as failure:
                    error = failure
                    # A crashed worker can leave compiler descendants behind even
                    # though the worker itself has already been reaped by poll().
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise
                finally:
                    diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=error)
                    del active[process]
            if active:
                time.sleep(0.05)
    except BaseException as failure:
        stop_tasks(list(active))
        for process, (_, record, _, started) in active.items():
            diagnostics.finish_phase(record, seconds=time.monotonic() - started, error=failure)
            record["status"] = "cancelled"
        diagnostics.save()
        raise
    return results


def _worker(path):
    request = json.loads(Path(path).read_text())
    try:
        result = _function(request["worker"])(**request["kwargs"])
        if request["result"] is not None:
            output = Path(request["result"])
            temporary = output.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(output)
    except BaseException:
        print(
            f"[worker] failed (pid={os.getpid()}, worker={request.get('worker')}, request={path})",
            flush=True,
        )
        traceback.print_exc()
        raise


if __name__ == "__main__":
    _worker(sys.argv[1])
