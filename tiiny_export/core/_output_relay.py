"""Drain captured descriptors independently of a native producer's Python GIL."""

from __future__ import annotations

import errno
import json
import os
import select
import sys


def _write_all(descriptor: int, data: bytes) -> None:
    remaining = memoryview(data)
    while remaining:
        written = os.write(descriptor, remaining)
        if not written:
            raise OSError(errno.EIO, "output relay made no write progress")
        remaining = remaining[written:]


def main() -> int:
    options = json.loads(sys.argv[1])
    source, stop = options["source"], options["stop"]
    destinations, terminal = options["destinations"], options["terminal"]
    stopped, error = False, None
    while True:
        readable, _, _ = select.select([source] if stopped else [source, stop], [], [], 0.05)
        if not readable:
            if stopped:
                break
            continue
        if stop in readable:
            os.read(stop, 1)
            stopped = True
        if source not in readable:
            continue
        data = os.read(source, 65536)
        if not data:
            break
        for destination in destinations:
            try:
                _write_all(destination, data)
            except OSError as failure:
                error = error or failure
        if terminal is not None:
            try:
                _write_all(terminal, data)
            except OSError:
                pass
    if error is not None:
        os.write(2, json.dumps({"errno": error.errno, "message": error.strerror or str(error)}).encode())
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
