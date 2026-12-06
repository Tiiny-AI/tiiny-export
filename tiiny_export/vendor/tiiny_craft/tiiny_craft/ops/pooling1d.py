"""One-dimensional pooling via the same singleton-axis lowering as xhquant."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..backends.mlir import pooling1d as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ._validation import _spatial
from .pooling import AvgPool2d, MaxPool2d


@dataclass(frozen=True)
class _Pool1d:
    kernel_size: int | tuple[int]
    stride: int | tuple[int] | None = None
    padding: int | tuple[int] = 0
    ceil_mode: bool = False
    saturate: bool = field(default=False, kw_only=True)
    _operator: AvgPool2d | MaxPool2d = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        kernel = _spatial(self.kernel_size, 1, "kernel_size")[0]
        stride = kernel if self.stride is None else _spatial(self.stride, 1, "stride")[0]
        padding = _spatial(self.padding, 1, "padding", 0)[0]
        object.__setattr__(self, "kernel_size", kernel)
        object.__setattr__(self, "stride", stride)
        object.__setattr__(self, "padding", padding)

    @operation(_mlir.lower_pool1d)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class AvgPool1d(_Pool1d):
    """FP16 CL/NCL average pooling with native Pool2d accumulation semantics."""

    count_include_pad: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            "_operator",
            AvgPool2d(
                (self.kernel_size, 1),
                (self.stride, 1),
                (self.padding, 0),
                self.ceil_mode,
                self.count_include_pad,
                saturate=self.saturate,
            ),
        )


@dataclass(frozen=True)
class MaxPool1d(_Pool1d):
    """FP16 CL/NCL value-only max pooling; the backend currently requires dilation=1."""

    dilation: int | tuple[int] = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        dilation = _spatial(self.dilation, 1, "dilation")[0]
        object.__setattr__(self, "dilation", dilation)
        object.__setattr__(
            self,
            "_operator",
            MaxPool2d(
                (self.kernel_size, 1),
                (self.stride, 1),
                (self.padding, 0),
                self.ceil_mode,
                (dilation, 1),
                saturate=self.saturate,
            ),
        )
