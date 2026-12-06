"""Runtime slice starts with static output lengths, axes and integer strides."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import dynamic_slice as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


def _integers(value: int | tuple[int, ...], name: str) -> tuple[int, ...]:
    values = (value,) if type(value) is int else value
    if not isinstance(values, tuple) or not values or any(type(v) is not int for v in values):
        raise ValueError(f"{name} must be an int or a nonempty tuple of ints")
    return values


@dataclass(frozen=True)
class DynamicSlice:
    """Select start + arange(valid_length) * step on each axis.

    Runtime starts must be nonnegative and every selected coordinate in bounds.
    No implicit clipping, negative-index normalization or host reads are performed.
    Only positive steps are supported by native DynamicSlice. Reverse and zero
    steps are rejected instead of synthesizing an eager index_select graph.
    """

    valid_length: int | tuple[int, ...]
    axes: int | tuple[int, ...]
    steps: int | tuple[int, ...] = 1

    def __post_init__(self) -> None:
        lengths = _integers(self.valid_length, "valid_length")
        axes = _integers(self.axes, "axes")
        steps = (self.steps,) * len(axes) if type(self.steps) is int else _integers(self.steps, "steps")
        if len(lengths) != len(axes) or len(steps) != len(axes):
            raise ValueError("valid_length, axes and steps must have matching lengths")
        if any(v <= 0 for v in lengths):
            raise ValueError("valid_length must be positive")
        if any(step <= 0 for step in steps):
            raise NotImplementedError("native DynamicSlice requires positive steps")
        object.__setattr__(self, "valid_length", lengths)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "steps", steps)

    @operation(_mlir.lower_dynamic_slice)
    def __call__(self, x: Tensor, starts: Tensor) -> Tensor: ...


def dynamic_slice(
    x: Tensor,
    starts: Tensor,
    valid_length: int | tuple[int, ...],
    axes: int | tuple[int, ...],
    steps: int | tuple[int, ...] = 1,
) -> Tensor:
    return DynamicSlice(valid_length, axes, steps)(x, starts)
