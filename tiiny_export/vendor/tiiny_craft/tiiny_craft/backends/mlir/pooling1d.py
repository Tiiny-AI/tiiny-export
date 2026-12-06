"""MLIR implementations for pooling1d operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir

from ...ir.tensor import f16_shape, reshape


def lower_pool1d(self, x: ir.Value) -> ir.Value:
    shape = f16_shape(x)
    if len(shape) not in (2, 3):
        raise ValueError("1D pooling requires CL or NCL input")
    batched = shape if len(shape) == 3 else (1, *shape)
    result = self._operator(reshape(x, (*batched, 1)))
    output = tuple(result.type.shape[:-1])
    return reshape(result, output if len(shape) == 3 else output[1:])
