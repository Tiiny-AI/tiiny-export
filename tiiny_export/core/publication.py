"""Replace a declared set of package files and roll back a failed registry commit."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def publish_files(root: Path, files: Mapping[str, Path], *, commit_paths: tuple[str, ...] = ()):
    """Stage complete files on the destination filesystem before replacing them."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=root) as temporary:
        staging = Path(temporary)
        for relative, source in files.items():
            target = root / relative
            if Path(relative).is_absolute() or not target.resolve().is_relative_to(root) or target == root:
                raise ValueError(f"invalid package destination: {relative}")
            prepared = staging / "new" / relative
            prepared.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, prepared)
            except OSError:
                shutil.copy2(source, prepared)
        installed = []
        try:
            for relative in files:
                target = root / relative
                backup = staging / "previous" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                previous = target.exists()
                if previous:
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    target.replace(backup)
                installed.append((target, backup, previous))
                (staging / "new" / relative).replace(target)
            for relative in commit_paths:
                target = root / relative
                if Path(relative).is_absolute() or not target.resolve().is_relative_to(root) or relative in files:
                    raise ValueError(f"invalid commit destination: {relative}")
                backup = staging / "previous" / relative
                previous = target.is_file()
                if previous:
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup)
                installed.append((target, backup, previous))
            yield
        except BaseException:
            for target, backup, previous in reversed(installed):
                target.unlink(missing_ok=True)
                if previous:
                    backup.replace(target)
            raise
