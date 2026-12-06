"""Logical operators with PyTorch weight layouts and explicit external weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar, Literal

from ..backends.mlir import normalization as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight
from ._validation import _positive


@dataclass(frozen=True)
class RMSNorm:
    hidden_size: int
    eps: float = 1e-6

    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        _positive(self.hidden_size, "hidden_size")
        _epsilon(self.eps)

    @operation(_mlir.lower_rms_norm)
    def __call__(self, x: Tensor, weight: Tensor | Weight) -> Tensor: ...


def _epsilon(eps: float) -> None:
    if isinstance(eps, bool) or not isfinite(eps) or not 1.401298464324817e-45 <= eps <= 3.4028234663852886e38:
        raise ValueError("eps must be positive and representable in FP32")


@operation(_mlir._affine)
def _affine(value: Tensor | Weight | None, shape: tuple[int, ...], default: float) -> Tensor: ...


@operation(_mlir._norm)
def _norm(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    axes: tuple[int, ...],
    eps: float,
    *,
    force_fp32: bool,
    saturate: bool,
) -> Tensor: ...


@dataclass(frozen=True)
class LayerNorm:
    """FP16 I/O and FP32 sum/epsilon; default matches the functional frontend.

    Set force_fp32=False for the QLayerNorm module's missing-config default.
    """

    normalized_shape: int | tuple[int, ...]
    eps: float = 1e-5
    force_fp32: bool = True

    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if type(self.force_fp32) is not bool:
            raise TypeError("force_fp32 must be bool")
        shape = (self.normalized_shape,) if type(self.normalized_shape) is int else tuple(self.normalized_shape)
        if not shape:
            raise ValueError("normalized_shape must not be empty")
        for size in shape:
            _positive(size, "normalized_shape dimension")
        object.__setattr__(self, "normalized_shape", shape)
        _epsilon(self.eps)

    @operation(_mlir.lower_layer_norm)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | None = None, bias: Tensor | Weight | None = None
    ) -> Tensor: ...


@dataclass(frozen=True)
class GroupNorm:
    """Channel-first [N,C,...] normalization over each group's channels and spatial axes."""

    num_groups: int
    num_channels: int
    eps: float = 1e-5
    force_fp32: bool = False

    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        _positive(self.num_groups, "num_groups")
        if type(self.force_fp32) is not bool:
            raise TypeError("force_fp32 must be bool")
        _positive(self.num_channels, "num_channels")
        if self.num_channels % self.num_groups:
            raise ValueError("num_channels must be divisible by num_groups")
        _epsilon(self.eps)

    @operation(_mlir.lower_group_norm)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | None = None, bias: Tensor | Weight | None = None
    ) -> Tensor: ...


@dataclass(frozen=True)
class Normalization:
    """Vector x / max(norm(x, p), eps), along one axis; p is 1 or 2."""

    p: int = 2
    dim: int = 1
    eps: float = 1e-12
    force_fp32: bool = False
    sum_dtype: Literal["fp16", "fp32"] | None = field(default=None, kw_only=True)
    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        if self.sum_dtype not in (None, "fp16", "fp32"):
            raise ValueError("sum_dtype must be fp16, fp32 or None")
        if type(self.p) is not int or self.p not in (1, 2):
            raise ValueError("Normalization supports integer p=1 or p=2")
        if type(self.dim) is not int or type(self.force_fp32) is not bool:
            raise TypeError("dim must be int and force_fp32 must be bool")
        _epsilon(self.eps)

    @operation(_mlir.lower_normalization)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class BatchNorm:
    """Inference-only channel-first BatchNorm; FP16 arithmetic, matching xhquanttool defaults."""

    num_features: int
    eps: float = 1e-5

    def __post_init__(self) -> None:
        _positive(self.num_features, "num_features")
        _epsilon(self.eps)
        if not 2**-24 <= self.eps <= 65504:
            raise ValueError("BatchNorm eps must be positive and representable in FP16")

    @operation(_mlir.lower_batch_norm)
    def __call__(
        self,
        x: Tensor,
        running_mean: Tensor | Weight,
        running_var: Tensor | Weight,
        weight: Tensor | Weight | None = None,
        bias: Tensor | Weight | None = None,
    ) -> Tensor: ...


@dataclass(frozen=True)
class InstanceNorm:
    """Per-instance spatial statistics, no running-statistics updates or state."""

    num_features: int
    eps: float = 1e-5
    saturate: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.saturate) is not bool:
            raise TypeError("saturate must be bool")
        _positive(self.num_features, "num_features")
        _epsilon(self.eps)

    @operation(_mlir.lower_instance_norm)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | None = None, bias: Tensor | Weight | None = None
    ) -> Tensor: ...


class _SpatialInstanceNorm(InstanceNorm):
    spatial_rank: ClassVar[int]

    @operation(_mlir.lower_spatial_instance_norm)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | None = None, bias: Tensor | Weight | None = None
    ) -> Tensor: ...


class InstanceNorm1d(_SpatialInstanceNorm):
    """CL/NCL input-statistics normalization; no running-state updates."""

    spatial_rank: ClassVar[int] = 1


class InstanceNorm2d(_SpatialInstanceNorm):
    """CHW/NCHW input-statistics normalization; no running-state updates."""

    spatial_rank: ClassVar[int] = 2


@dataclass(frozen=True)
class AdaRMSNorm:
    """Native RMS normalization with a runtime FP16 weight.

    For non-last reduce_dim, weight is expressed in the layout with that axis
    moved last, matching xhquant's pre/post permutation convention.
    """

    hidden_size: int
    eps: float = 1e-6
    reduce_dim: int = -1

    def __post_init__(self) -> None:
        _positive(self.hidden_size, "hidden_size")
        _epsilon(self.eps)

    @operation(_mlir.lower_ada_rms_norm)
    def __call__(self, x: Tensor, weight: Tensor | Weight) -> Tensor: ...


@dataclass(frozen=True)
class LayerNormChannelFirst(LayerNorm):
    """xhquant LayerNorm after moving channel axis last, for NCL/NCHW inputs."""

    @operation(_mlir.lower_layer_norm_channel_first)
    def __call__(
        self, x: Tensor, weight: Tensor | Weight | None = None, bias: Tensor | Weight | None = None
    ) -> Tensor: ...
