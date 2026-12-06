"""Static channel-first 2D pooling and adaptive/global pooling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from ..backends.mlir import pooling as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._validation import _spatial


@dataclass(frozen=True)
class _Pool2d:
    kernel_size: int | tuple[int, int]
    stride: int | tuple[int, int] | None = None
    padding: int | tuple[int, int] = 0
    ceil_mode: bool = False
    saturate: bool = field(default=False, kw_only=True)
    kind: ClassVar[str]

    def __post_init__(self) -> None:
        kernel = _spatial(self.kernel_size, 2, "kernel_size")
        object.__setattr__(self, "kernel_size", kernel)
        object.__setattr__(self, "stride", kernel if self.stride is None else _spatial(self.stride, 2, "stride"))
        padding = _spatial(self.padding, 2, "padding", 0)
        if any(p > k // 2 for p, k in zip(padding, kernel)):
            raise ValueError("padding must not exceed half the kernel size")
        object.__setattr__(self, "padding", padding)
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if type(self.ceil_mode) is not bool:
            raise TypeError("ceil_mode must be bool")

    @operation(_mlir.lower_pool2d)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class AvgPool2d(_Pool2d):
    count_include_pad: bool = True
    kind: ClassVar[str] = "average"

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.count_include_pad) is not bool:
            raise TypeError("count_include_pad must be bool")


@dataclass(frozen=True)
class MaxPool2d(_Pool2d):
    dilation: int | tuple[int, int] = 1
    kind: ClassVar[str] = "max"

    def __post_init__(self) -> None:
        super().__post_init__()
        dilation = _spatial(self.dilation, 2, "dilation")
        if dilation != (1, 1):
            raise ValueError("MaxPool2d currently requires dilation=1: native Pool2d shape inference ignores dilation")
        object.__setattr__(self, "dilation", dilation)


@dataclass(frozen=True)
class _AdaptivePool2d:
    output_size: int | tuple[int | None, int | None]
    kind: ClassVar[str]

    def __post_init__(self) -> None:
        size = (self.output_size,) * 2 if type(self.output_size) is int else self.output_size
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise ValueError("output_size must be an integer or two dimensions")
        if any(value is not None and (type(value) is not int or value <= 0) for value in size):
            raise ValueError("output_size dimensions must be positive integers or None")
        object.__setattr__(self, "output_size", tuple(size))

    @operation(_mlir.lower_adaptive_pool2d)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class AdaptiveAvgPool2d(_AdaptivePool2d):
    kind: ClassVar[str] = "average"


@dataclass(frozen=True)
class AdaptiveMaxPool2d(_AdaptivePool2d):
    kind: ClassVar[str] = "max"


class GlobalAveragePool:
    @operation(_mlir.lower_global_average_pool)
    def __call__(self, x: Tensor) -> Tensor: ...


class GlobalMaxPool:
    @operation(_mlir.lower_global_max_pool)
    def __call__(self, x: Tensor) -> Tensor: ...
