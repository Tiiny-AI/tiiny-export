"""Parameter-owning LayerNorm and GroupNorm modules."""

from typing import ClassVar

from ..ops.normalization import GroupNorm as GroupNormOp
from ..ops.normalization import InstanceNorm as InstanceNormOp
from ..ops.normalization import InstanceNorm1d as InstanceNorm1dOp
from ..ops.normalization import InstanceNorm2d as InstanceNorm2dOp
from ..ops.normalization import LayerNorm as LayerNormOp
from ..ops.normalization import LayerNormChannelFirst as LayerNormChannelFirstOp
from ..ops.normalization import RMSNorm as RMSNormOp
from ..types import Tensor
from .module import Module
from .parameters import Parameter


class RMSNorm(Module):
    def __init__(self, hidden_size: int, *, eps: float = 1e-6, saturate: bool = False) -> None:
        self._operator = RMSNormOp(hidden_size, eps, saturate=saturate)
        self.weight = Parameter((hidden_size,))

    def forward(self, x: Tensor) -> Tensor:
        return self._operator(x, self.weight.value())

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class LayerNorm(Module):
    operator_type: ClassVar[type[LayerNormOp]] = LayerNormOp

    def __init__(
        self,
        normalized_shape: int | tuple[int, ...],
        *,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        force_fp32: bool = True,
        saturate: bool = False,
    ) -> None:
        if type(elementwise_affine) is not bool or type(bias) is not bool:
            raise TypeError("elementwise_affine and bias must be bool")
        self._operator = self.operator_type(normalized_shape, eps, force_fp32=force_fp32, saturate=saturate)
        self.weight = Parameter(self._operator.normalized_shape) if elementwise_affine else None
        self.bias = Parameter(self._operator.normalized_shape) if elementwise_affine and bias else None

    def forward(self, x: Tensor) -> Tensor:
        return self._operator(
            x,
            self.weight.value() if self.weight is not None else None,
            self.bias.value() if self.bias is not None else None,
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class GroupNorm(Module):
    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        *,
        eps: float = 1e-5,
        affine: bool = True,
        force_fp32: bool = False,
        saturate: bool = False,
    ) -> None:
        if type(affine) is not bool:
            raise TypeError("affine must be bool")
        self._operator = GroupNormOp(num_groups, num_channels, eps, force_fp32=force_fp32, saturate=saturate)
        self.weight = Parameter((num_channels,)) if affine else None
        self.bias = Parameter((num_channels,)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        return self._operator(
            x,
            self.weight.value() if self.weight is not None else None,
            self.bias.value() if self.bias is not None else None,
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class BatchNorm(Module):
    """Inference-only module; running statistics are captured checkpoint constants."""

    def __init__(self, num_features: int, *, eps: float = 1e-5, affine: bool = True) -> None:
        from ..ops.normalization import BatchNorm as BatchNormOp

        if type(affine) is not bool:
            raise TypeError("affine must be bool")
        self._operator = BatchNormOp(num_features, eps)
        self.running_mean = Parameter((num_features,))
        self.running_var = Parameter((num_features,))
        self.weight = Parameter((num_features,)) if affine else None
        self.bias = Parameter((num_features,)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        return self._operator(
            x,
            self.running_mean.value(),
            self.running_var.value(),
            self.weight.value() if self.weight is not None else None,
            self.bias.value() if self.bias is not None else None,
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class InstanceNorm(Module):
    operator_type: ClassVar[type[InstanceNormOp]] = InstanceNormOp

    def __init__(
        self,
        num_features: int,
        *,
        eps: float = 1e-5,
        affine: bool = False,
        saturate: bool = False,
    ) -> None:
        if type(affine) is not bool:
            raise TypeError("affine must be bool")
        self._operator = self.operator_type(num_features, eps, saturate=saturate)
        self.weight = Parameter((num_features,)) if affine else None
        self.bias = Parameter((num_features,)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        return self._operator(
            x,
            self.weight.value() if self.weight is not None else None,
            self.bias.value() if self.bias is not None else None,
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class LayerNormChannelFirst(LayerNorm):
    """Parameter-owning channel-first LayerNorm using the same checkpoint ABI."""

    operator_type: ClassVar[type[LayerNormOp]] = LayerNormChannelFirstOp


class InstanceNorm1d(InstanceNorm):
    """Checkpoint affine parameters for CL/NCL input-statistics normalization."""

    operator_type: ClassVar[type[InstanceNormOp]] = InstanceNorm1dOp


class InstanceNorm2d(InstanceNorm):
    """Checkpoint affine parameters for CHW/NCHW input-statistics normalization."""

    operator_type: ClassVar[type[InstanceNormOp]] = InstanceNorm2dOp
