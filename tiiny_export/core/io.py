"""Atomic serialization shared by export runs, tasks and artifact manifests."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def _json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return os.fspath(value)

def write_json(path: str | Path, document: Any, *, indent=2, ensure_ascii=False) -> None:
    """Atomically write a JSON manifest so reruns never leave a partial file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=indent, ensure_ascii=ensure_ascii, default=_json_default)
            stream.write("\n")
        os.chmod(temporary, target.stat().st_mode & 0o777 if target.exists() else 0o644)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

