"""Shared static shape and operator argument checks."""

from collections.abc import Sequence

from ..types import Tensor
from ..weights.policy import QuantizationPolicy
from ..weights.precision import HMFP
from .tensor_core import f16_shape


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _spatial(value: int | Sequence[int], rank: int, name: str, minimum: int = 1) -> tuple[int, ...]:
    try:
        values = (value,) * rank if type(value) is int else tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer or a sequence of {rank} integers") from error
    if len(values) != rank or any(type(v) is not int or v < minimum for v in values):
        raise ValueError(f"{name} must contain {rank} integers >= {minimum}")
    return values


def _precision(value: HMFP | QuantizationPolicy | None) -> None:
    if isinstance(value, QuantizationPolicy):
        value.require_lowering()
    if value is not None and not isinstance(value, HMFP):
        raise TypeError("precision must be HMFP or None (compiler-selected compute precision)")


def _bias(value: Tensor | None, channels: int) -> None:
    if value is not None and f16_shape(value) != (channels,):
        raise ValueError(f"bias must have shape ({channels},)")
