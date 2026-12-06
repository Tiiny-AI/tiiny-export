"""Explicit operator registration with no reference fallback to MLIR."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np

from .context import current_session


_torch: dict[Callable, Callable] = {}


def register(operator: Callable) -> Callable:
    """Associate a declaration with one Torch implementation."""

    def decorate(implementation: Callable) -> Callable:
        if operator in _torch:
            raise ValueError(f"duplicate Torch implementation for {operator.__qualname__}")
        _torch[operator] = implementation
        return implementation

    return decorate


def operation(lower: Callable) -> Callable:
    """Keep the declaration signature while selecting a separately stored implementation."""

    def decorate(declaration: Callable) -> Callable:
        @wraps(declaration)
        def invoke(*args: Any, **kwargs: Any) -> Any:
            context = current_session()
            if context is None:
                return lower(*args, **kwargs)
            implementation = _torch.get(invoke)
            if implementation is None:
                raise NotImplementedError(f"Torch backend does not implement {declaration.__qualname__}")
            # SDK CppScalar reference execution produces NumPy control tensors.
            args = tuple(context.to_device(value) if isinstance(value, np.ndarray) else value for value in args)
            kwargs = {
                name: context.to_device(value) if isinstance(value, np.ndarray) else value
                for name, value in kwargs.items()
            }
            result = implementation(context, *args, **kwargs)
            if context.observer is not None:
                context.observer(invoke, args, kwargs, result)
            return result

        return invoke

    return decorate
