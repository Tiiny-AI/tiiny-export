"""Static shape and NCHW spatial rearrangements using native tensor operations."""

from dataclasses import dataclass
from math import prod
from typing import Literal

from ..backends.mlir import rearrange as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import _axis
from .tensor_core import reshape, shape_of


@dataclass(frozen=True)
class Reshape:
    """Explicit positive dimensions; same contract as craft.reshape."""

    shape: tuple[int, ...]

    @operation(_mlir.lower_reshape)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class Transpose:
    """A complete permutation, rather than a pair of dimensions to swap."""

    axes: tuple[int, ...]

    @operation(_mlir.lower_transpose)
    def __call__(self, x: Tensor) -> Tensor: ...


def flatten(x: Tensor, start_dim: int = 1, end_dim: int = -1) -> Tensor:
    shape = shape_of(x)
    start, end = _axis(start_dim, len(shape)), _axis(end_dim, len(shape))
    if start > end:
        raise ValueError("flatten start_dim must not exceed end_dim")
    return reshape(x, (*shape[:start], prod(shape[start : end + 1]), *shape[end + 1 :]))


@dataclass(frozen=True)
class Flatten:
    """PyTorch nn.Flatten semantics: collapse an inclusive dimension range."""

    start_dim: int = 1
    end_dim: int = -1

    @operation(_mlir.lower_flatten)
    def __call__(self, x: Tensor) -> Tensor: ...


def squeeze(x: Tensor, dim: int | tuple[int, ...] | None = None) -> Tensor:
    shape = shape_of(x)
    dims = tuple(range(len(shape))) if dim is None else (dim,) if type(dim) is int else dim
    if not isinstance(dims, tuple):
        raise ValueError("squeeze dim must be int, tuple of ints, or None")
    axes = tuple(_axis(d, len(shape)) for d in dims)
    if len(set(axes)) != len(axes):
        raise ValueError("squeeze axes must be unique")
    target = tuple(size for axis, size in enumerate(shape) if size != 1 or axis not in axes)
    if not target:
        raise ValueError("squeeze to a rank-zero tensor is not supported; retain one singleton dimension")
    return reshape(x, target)


@dataclass(frozen=True)
class Squeeze:
    """PyTorch squeeze semantics; selected non-singleton dimensions are retained."""

    dim: int | tuple[int, ...] | None = None

    @operation(_mlir.lower_squeeze)
    def __call__(self, x: Tensor) -> Tensor: ...


def unsqueeze(x: Tensor, dim: int) -> Tensor:
    shape = shape_of(x)
    axis = _axis(dim, len(shape) + 1)
    return reshape(x, (*shape[:axis], 1, *shape[axis:]))


@dataclass(frozen=True)
class Unsqueeze:
    dim: int

    @operation(_mlir.lower_unsqueeze)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class _SpatialRearrangement:
    blocksize: int
    mode: Literal["DCR", "CRD"] = "DCR"

    def __post_init__(self) -> None:
        if type(self.blocksize) is not int or self.blocksize <= 0:
            raise ValueError("blocksize must be a positive integer")
        if self.mode not in ("DCR", "CRD"):
            raise ValueError("mode must be DCR or CRD")


@dataclass(frozen=True)
class DepthToSpace(_SpatialRearrangement):
    """NCHW depth-to-space; CRD matches PyTorch pixel_shuffle."""

    @operation(_mlir.lower_depth_to_space)
    def __call__(self, x: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class SpaceToDepth(_SpatialRearrangement):
    """NCHW inverse of DepthToSpace; CRD matches PyTorch pixel_unshuffle."""

    @operation(_mlir.lower_space_to_depth)
    def __call__(self, x: Tensor) -> Tensor: ...


def roll(x: Tensor, shifts: int | tuple[int, ...], dims: int | tuple[int, ...] | None = None) -> Tensor:
    """Static circular shifts; dims=None rolls flattened storage then restores shape."""
    from .tensor import Slice, concat

    source = shape_of(x)
    offsets = (shifts,) if type(shifts) is int else shifts
    if not isinstance(offsets, tuple) or not offsets or any(type(s) is not int for s in offsets):
        raise ValueError("shifts must be an int or nonempty tuple of ints")
    flattened = dims is None
    if flattened:
        if len(offsets) != 1:
            raise ValueError("roll without dims requires a single shift")
        x = reshape(x, (prod(source),))
        axes = (0,)
    else:
        axes = (dims,) if type(dims) is int else dims
        if not isinstance(axes, tuple) or len(axes) != len(offsets):
            raise ValueError("roll shifts and dims must have matching lengths")
        axes = tuple(_axis(axis, len(source)) for axis in axes)
    # Merge repeated axes so each affected dimension needs at most two slices.
    for axis in dict.fromkeys(axes):
        size = shape_of(x)[axis]
        shift = sum(offset for offset, dim in zip(offsets, axes) if dim == axis) % size
        if shift:
            x = concat((Slice(axis, size - shift, size)(x), Slice(axis, 0, size - shift)(x)), axis)
    return reshape(x, source) if flattened else x


@dataclass(frozen=True)
class Roll:
    shifts: int | tuple[int, ...]
    dims: int | tuple[int, ...] | None = None

    @operation(_mlir.lower_roll)
    def __call__(self, x: Tensor) -> Tensor: ...
