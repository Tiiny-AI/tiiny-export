"""Explicit packed activation storage at graph boundaries."""

from ..backends.mlir import packing as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.pack_hmfp8)
def _pack_hmfp8(x: Tensor, *, axis: int) -> Tensor: ...


def pack_hmfp8(x: Tensor, *, axis: int) -> Tensor:
    """Store FP16 activations as g32e8, grouping 64 elements along ``axis``.

    Use a matching ``tir.TensorSpec(..., 'int8', packing=tir.Hmfp8Packing(axis))``
    for the native workspace. Torch retains floating reference values, dtype and
    device, as for other Craft quantized operations; it does not emulate packing.
    """
    if type(axis) is not int or axis < 0:
        raise ValueError("HMFP8 packing requires a nonnegative integer axis")
    return _pack_hmfp8(x, axis=axis)
