"""Lower packed activations through the SDK's explicit storage contract."""

import tiiny_ir as tir
from mlir_hmcc import ir


def pack_hmfp8(x: ir.Value, *, axis: int) -> ir.Value:
    return tir.pack_hmfp8(x, tir.Hmfp8Packing(axis=axis))
