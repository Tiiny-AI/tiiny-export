"""Convolution modules declaring checkpoint layouts without loading weights."""

from typing import ClassVar

import tiiny_ir as tir

from ..ops import conv
from ..types import Tensor
from ..weights import HMFP, QuantizationPolicy, SSFPConv2dWeights
from .module import Module
from .parameters import OperandLayout, Parameter, ParameterQuantization


class _Convolution(Module):
    def _declare(self, operator: conv._Conv, bias: bool) -> None:
        if type(bias) is not bool:
            raise TypeError("bias must be bool")
        self._operator = operator
        channels = (
            (operator.in_channels, operator.out_channels // operator.groups)
            if operator.transposed
            else (operator.out_channels, operator.in_channels // operator.groups)
        )
        if isinstance(operator.precision, QuantizationPolicy):
            kh, kw = operator.kernel_size
            blocks = kh * kw * ((operator.in_channels // operator.groups + 63) // 64)
            self.weight = Parameter((*channels, *operator.kernel_size))
            self._parameter_layouts = {
                self.weight: OperandLayout(
                    "ssfp_conv2d",
                    (("bits", operator.precision.weights.bits),),
                    (
                        ("mantissa", tir.TensorSpec((blocks, 64, operator.out_channels), "int8")),
                        ("scale", tir.TensorSpec((blocks, 1, operator.out_channels))),
                    ),
                )
            }
        else:
            self.weight = Parameter((*channels, *operator.kernel_size))
        self.bias = Parameter((operator.out_channels,)) if bias else None

    def quantized_parameters(self) -> tuple[ParameterQuantization, ...]:
        return ()

    def forward(self, x: Tensor) -> Tensor:
        if isinstance(self._operator.precision, QuantizationPolicy):
            mantissa, scale = self.weight.value()
            return self._operator(
                x,
                SSFPConv2dWeights(mantissa, scale, self.bias.value() if self.bias is not None else None),
            )
        return self._operator(x, self.weight.value(), self.bias.value() if self.bias is not None else None)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class Conv1d(_Convolution):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        *,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        layout: str = "NCL",
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
    ) -> None:
        self._declare(
            conv.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                layout=layout,
                precision=precision,
            ),
            bias,
        )


class Conv2d(_Convolution):
    operator_type: ClassVar[type[conv.Conv2d]] = conv.Conv2d

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        *,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        layout: str = "NCHW",
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
    ) -> None:
        self._declare(
            self.operator_type(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                layout=layout,
                precision=precision,
            ),
            bias,
        )


class Conv3d(_Convolution):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        *,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        layout: str = "NCDHW",
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
    ) -> None:
        self._declare(
            conv.Conv3d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                layout=layout,
                precision=precision,
            ),
            bias,
        )


class ConvTranspose1d(_Convolution):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        *,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        layout: str = "NCL",
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
        output_padding: int | tuple[int, ...] = 0,
    ) -> None:
        self._declare(
            conv.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                layout=layout,
                precision=precision,
                output_padding=output_padding,
            ),
            bias,
        )


class ConvTranspose2d(_Convolution):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        *,
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
        groups: int = 1,
        bias: bool = True,
        layout: str = "NCHW",
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
        output_padding: int | tuple[int, ...] = 0,
    ) -> None:
        self._declare(
            conv.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                layout=layout,
                precision=precision,
                output_padding=output_padding,
            ),
            bias,
        )


class FusedConvReLU2d(Conv2d):
    """Conv2d parameters with native fused ReLU compute."""

    operator_type: ClassVar[type[conv.Conv2d]] = conv.FusedConvReLU2d


def is_depthwise_multiplier_1_conv1d(module: object) -> bool:
    """Classify craft Conv1d modules/operators without loading parameters.

    Each input channel must produce exactly one output channel. Transposed
    convolutions and unrelated objects are false, even with matching fields.
    This is a craft API; it intentionally does not import torch to classify
    torch.nn modules.
    """
    operator = module._operator if isinstance(module, Conv1d) else module
    return (
        isinstance(operator, conv.Conv1d)
        and not operator.transposed
        and operator.groups == operator.in_channels == operator.out_channels
    )
