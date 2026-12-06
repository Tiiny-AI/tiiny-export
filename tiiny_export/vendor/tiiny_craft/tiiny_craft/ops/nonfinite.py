"""Floating-point classification and replacement without arithmetic on NaN/Inf."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import nonfinite as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .comparison import greater, less
from .logical import logical_and
from .tensor import where


@operation(_mlir._limit)
def _limit(x: Tensor) -> float | None: ...


@operation(_mlir._false_like)
def _false_like(x: Tensor) -> Tensor: ...


@operation(_mlir._replacement)
def _replacement(value: int | float, x: Tensor) -> Tensor: ...


def isnan(x: Tensor) -> Tensor:
    return _false_like(x) if _limit(x) is None else _classify(x, "isnan")


@operation(_mlir._classify)
def _classify(x: Tensor, kind: str) -> Tensor: ...


class IsNaN:
    @operation(_mlir.lower_is_na_n)
    def __call__(self, x: Tensor) -> Tensor: ...


def isinf(x: Tensor, *, detect_positive: bool = True, detect_negative: bool = True) -> Tensor:
    limit = _limit(x)
    if type(detect_positive) is not bool or type(detect_negative) is not bool:
        raise TypeError("detect_positive and detect_negative must be bool")
    if limit is None:
        return _false_like(x)
    if detect_positive and detect_negative:
        return _classify(x, "isinf")
    if detect_positive:
        return logical_and(_classify(x, "isinf"), greater(x, 0))
    if detect_negative:
        return logical_and(_classify(x, "isinf"), less(x, 0))
    return _false_like(x)


@dataclass(frozen=True)
class IsInf:
    detect_positive: bool = True
    detect_negative: bool = True

    @operation(_mlir.lower_is_inf)
    def __call__(self, x: Tensor) -> Tensor: ...


def nan_to_num(x: Tensor, nan: float = 0.0, posinf: float | None = None, neginf: float | None = None) -> Tensor:
    limit = _limit(x)
    if type(nan) not in (int, float) or any(
        value is not None and type(value) not in (int, float) for value in (posinf, neginf)
    ):
        raise TypeError("replacement values must be int/float constants")
    if limit is None:
        return x
    replacements = (nan, limit if posinf is None else posinf, -limit if neginf is None else neginf)
    nan_value, positive_value, negative_value = (_replacement(value, x) for value in replacements)
    result = where(isnan(x), nan_value, x)
    # ONNX export applies classifications sequentially to each replacement result.
    result = where(isinf(result, detect_negative=False), positive_value, result)
    return where(isinf(result, detect_positive=False), negative_value, result)


@dataclass(frozen=True)
class NanToNum:
    nan: float = 0.0
    posinf: float | None = None
    neginf: float | None = None

    @operation(_mlir.lower_nan_to_num)
    def __call__(self, x: Tensor) -> Tensor: ...
