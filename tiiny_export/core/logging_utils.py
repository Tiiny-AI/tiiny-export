from __future__ import annotations

import ctypes
import io
import json
import logging
import os
import subprocess
import sys
import threading
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path


_capture_lock = threading.RLock()


def _flush_output():
    sys.stdout.flush()
    sys.stderr.flush()
    ctypes.CDLL(None).fflush(None)


@contextmanager
def capture_output(path: str | Path, *, tee: bool = False, mirrors: tuple[Path, ...] = ()):
    """Capture Python, native and inherited subprocess output for a sequential phase.

    Mirrors retain enclosing phase/run logs without forwarding details to the
    terminal. Descriptor redirection is serialized, not a per-worker interface.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _capture_lock, ExitStack() as stack:
        log = stack.enter_context(path.open("ab", buffering=0))
        destinations = [log, *(stack.enter_context(target.open("ab", buffering=0)) for target in mirrors)]
        _flush_output()
        saved_stdout = stack.enter_context(os.fdopen(os.dup(1), "wb", buffering=0))
        saved_stderr = stack.enter_context(os.fdopen(os.dup(2), "wb", buffering=0))
        relay = stop_writer = source_writer = None
        relay_errors = b""
        if tee or mirrors:
            reader, writer = os.pipe()
            source_reader = stack.enter_context(os.fdopen(reader, "rb", buffering=0))
            source_writer = stack.enter_context(os.fdopen(writer, "wb", buffering=0))
            stop_reader_fd, stop_writer_fd = os.pipe()
            stop_reader = stack.enter_context(os.fdopen(stop_reader_fd, "rb", buffering=0))
            stop_writer = stack.enter_context(os.fdopen(stop_writer_fd, "wb", buffering=0))
            options = {
                "source": source_reader.fileno(),
                "stop": stop_reader.fileno(),
                "destinations": [destination.fileno() for destination in destinations],
                "terminal": saved_stdout.fileno() if tee else None,
            }
            descriptors = [options["source"], options["stop"], *options["destinations"]]
            if tee:
                descriptors.append(options["terminal"])
            # Native emitters can retain the GIL while filling this pipe. A Python
            # thread cannot drain it until the native call returns.
            relay = subprocess.Popen(
                [sys.executable, "-S", str(Path(__file__).with_name("_output_relay.py")), json.dumps(options)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=tuple(descriptors),
            )
            source_reader.close()
            stop_reader.close()
        else:
            writer = log.fileno()
        try:
            os.dup2(writer, 1)
            os.dup2(writer, 2)
            if source_writer is not None:
                source_writer.close()
            # Keep the real descriptor number, without owning it. A logger created
            # inside a phase may retain this stream after the phase has finished.
            output = io.TextIOWrapper(io.FileIO(1, "w", closefd=False), encoding="utf-8", write_through=True)
            errors_output = io.TextIOWrapper(io.FileIO(2, "w", closefd=False), encoding="utf-8", write_through=True)
            with redirect_stdout(output), redirect_stderr(errors_output):
                try:
                    yield
                finally:
                    _flush_output()
        finally:
            os.dup2(saved_stdout.fileno(), 1)
            os.dup2(saved_stderr.fileno(), 2)
            if relay is not None:
                # Libraries may retain dup(1/2); phase completion must not wait
                # for those unrelated descriptors to close before draining.
                stop_writer.close()
                _, relay_errors = relay.communicate()
        if relay is not None and relay.returncode:
            try:
                error = json.loads(relay_errors)
            except (ValueError, UnicodeDecodeError):
                raise RuntimeError(f"output relay failed ({relay.returncode}): {relay_errors.decode(errors='replace')}")
            raise OSError(error["errno"], error["message"])


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        force=True,
    )
