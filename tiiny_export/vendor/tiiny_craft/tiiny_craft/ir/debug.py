"""Opt-in semantic locations for a separate, non-compiling model capture."""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from functools import wraps
from itertools import islice

from mlir_hmcc import ir


_enabled: ContextVar[bool] = ContextVar("craft_readable_ir", default=False)
_paths: ContextVar[dict[int, str] | None] = ContextVar("craft_module_paths", default=None)
_counts: ContextVar[Counter[str] | None] = ContextVar("craft_operation_counts", default=None)


@contextmanager
def readable_ir() -> Iterator[None]:
    """Enable semantic locations only while lowering a diagnostic copy of a program."""
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def name_parameter(value: ir.Value, name: str) -> None:
    """Retain a logical parameter path without changing its SDK binding key."""
    if _enabled.get():
        value.owner.location = ir.Location.name(f"weights.{name}")


def _name_input(value: object, name: str) -> None:
    if isinstance(value, ir.BlockArgument):
        value.set_location(ir.Location.name(name))
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            _name_input(getattr(value, item.name), f"{name}.{item.name}")


def trace_forward(forward: Callable[..., object]) -> Callable[..., object]:
    """Preserve forward's public signature and add locations only in readable_ir()."""
    signature = inspect.signature(forward)

    @wraps(forward)
    def traced(module: object, *args: object, **kwargs: object) -> object:
        if not _enabled.get():
            return forward(module, *args, **kwargs)
        from ..nn.module import Module
        from ..nn.program import _recording

        if _recording.get() is not None:
            return forward(module, *args, **kwargs)

        paths = _paths.get()
        token = None
        counts_token = None
        if paths is None:
            paths = {}

            def visit(current: Module, path: str) -> None:
                if id(current) in paths:
                    return
                paths[id(current)] = path
                for name, child in vars(current).items():
                    if not name.startswith("_") and isinstance(child, Module):
                        visit(child, f"{path}.{name}" if path else name)

            visit(module, "")
            token = _paths.set(paths)
            counts_token = _counts.set(Counter())
        try:
            if token is not None:
                ir.InsertionPoint.current.block.owner.location = ir.Location.name(type(module).__name__)
                for name, value in signature.bind(module, *args, **kwargs).arguments.items():
                    if name != "self":
                        _name_input(value, name)
            block = ir.InsertionPoint.current.block
            offset = len(block.operations)
            result = forward(module, *args, **kwargs)
            scope = paths.get(id(module)) or "body"
            counts = _counts.get()
            assert counts is not None
            for operation in islice(block.operations, offset, None):
                if not operation.location.is_a_name():
                    name = f"{scope}.{operation.operation.name.rsplit('.', 1)[-1]}"
                    count = counts[name]
                    counts[name] += 1
                    operation.location = ir.Location.name(f"{name}_{count}" if count else name)
            return result
        finally:
            if token is not None:
                _paths.reset(token)
            if counts_token is not None:
                _counts.reset(counts_token)

    return traced
