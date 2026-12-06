"""Static convolution lowering; tensor transformations implement spatial semantics, not alignment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

from ..backends.mlir import conv as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.policy import QuantizationPolicy
from ..weights.precision import HMFP
from ..weights.specs import ConvWeights, Weight
from ..weights.ssfp import SSFPConv2dWeights
from ._validation import _positive, _precision, _spatial
from .ssfp_conv import SSFPConv2d


@operation(_mlir._zero_bias)
def _zero_bias(channels: int) -> Tensor: ...


@operation(_mlir._conv2d)
def _conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: Sequence[int],
    low: Sequence[int],
    high: Sequence[int],
    dilation: Sequence[int],
    groups: int,
    precision: HMFP | None,
    relu: bool = False,
) -> Tensor: ...


@operation(_mlir._conv_nd)
def _conv_nd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: Sequence[int],
    low: Sequence[int],
    high: Sequence[int],
    dilation: Sequence[int],
    groups: int,
    precision: HMFP | None,
    relu: bool = False,
) -> Tensor: ...


@dataclass(frozen=True)
class _Conv:
    with_relu: ClassVar[bool] = False
    in_channels: int
    out_channels: int
    kernel_size: int | tuple[int, ...]
    stride: int | tuple[int, ...] = 1
    padding: int | tuple[int, ...] = 0
    dilation: int | tuple[int, ...] = 1
    groups: int = 1
    layout: str = ""
    precision: HMFP | QuantizationPolicy | None = field(default_factory=QuantizationPolicy)
    rank: ClassVar[int]
    layouts: ClassVar[tuple[str, str]]
    transposed: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _positive(self.in_channels, "in_channels")
        _positive(self.out_channels, "out_channels")
        _positive(self.groups, "groups")
        if self.in_channels % self.groups or self.out_channels % self.groups:
            raise ValueError("in_channels and out_channels must be divisible by groups")
        for name in ("kernel_size", "stride", "padding", "dilation"):
            value = _spatial(getattr(self, name), self.rank, name, 0 if name == "padding" else 1)
            object.__setattr__(self, name, value)
        if self.layout not in self.layouts:
            raise ValueError(f"layout must be one of {self.layouts}")
        if isinstance(self.precision, QuantizationPolicy):
            self._ssfp_operator()
        else:
            _precision(self.precision)
        if isinstance(self.precision, HMFP) and (self.in_channels // self.groups) % 64:
            raise ValueError("explicit HMFP requires in_channels/groups divisible by 64")
        if self.transposed:
            output_padding = _spatial(self.output_padding, self.rank, "output_padding", 0)
            if any(p >= s and p >= d for p, s, d in zip(output_padding, self.stride, self.dilation)):
                raise ValueError("output_padding must be smaller than stride or dilation on each axis")
            object.__setattr__(self, "output_padding", output_padding)

    def _ssfp_operator(self) -> SSFPConv2d:
        if not isinstance(self.precision, QuantizationPolicy):
            raise TypeError("SSFP Conv requires QuantizationPolicy")
        if self.rank != 2 or self.transposed or self.dilation != (1, 1):
            raise NotImplementedError("SSFP Conv currently requires ordinary Conv2d with dilation=1")
        return SSFPConv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.groups,
            self.precision.weights.bits,
            self.layout,
            self.with_relu,
            activation_bits=self.precision.activations.bits,
        )

    def apply(self, x: Tensor, parameters: ConvWeights | SSFPConv2dWeights) -> Tensor:
        if isinstance(parameters, SSFPConv2dWeights):
            return self(x, parameters)
        return self(x, parameters.weight, parameters.bias)

    @operation(_mlir.lower_conv)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | SSFPConv2dWeights, bias: Tensor | Weight | None = None
    ) -> Tensor: ...


@dataclass(frozen=True)
class Conv1d(_Conv):
    layout: str = "NCL"
    rank: ClassVar[int] = 1
    layouts: ClassVar[tuple[str, str]] = ("NCL", "NLC")


@dataclass(frozen=True)
class Conv2d(_Conv):
    layout: str = "NCHW"
    rank: ClassVar[int] = 2
    layouts: ClassVar[tuple[str, str]] = ("NCHW", "NHWC")


@dataclass(frozen=True)
class Conv3d(_Conv):
    layout: str = "NCDHW"
    rank: ClassVar[int] = 3
    layouts: ClassVar[tuple[str, str]] = ("NCDHW", "NDHWC")


@dataclass(frozen=True)
class ConvTranspose1d(Conv1d):
    output_padding: int | tuple[int, ...] = 0
    transposed: ClassVar[bool] = True


@dataclass(frozen=True)
class ConvTranspose2d(Conv2d):
    output_padding: int | tuple[int, ...] = 0
    transposed: ClassVar[bool] = True


@dataclass(frozen=True)
class FusedConvReLU2d(Conv2d):
    """Native Conv2d with fused ReLU; checkpoint layout matches Conv2d."""

    with_relu: ClassVar[bool] = True
