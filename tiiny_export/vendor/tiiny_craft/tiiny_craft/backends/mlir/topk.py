"""MLIR implementations for topk operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.tensor import _axis


def lower_top_k(self, x: ir.Value) -> tuple[ir.Value, ir.Value]:
    shape = list(shape_of(x))
    element = x.type.element_type
    supported = (ir.F16Type.get(), ir.F32Type.get(), *(ir.IntegerType.get_signed(w) for w in (16, 32)))
    if element == ir.IntegerType.get_signed(8):
        raise NotImplementedError("native TopK does not support INT8; no implicit widening is inserted")
    if element not in supported:
        raise TypeError("TopK supports FP16/FP32 and signed INT16/32")
    axis = _axis(self.dim, len(shape))
    if self.k > shape[axis]:
        raise ValueError("TopK k exceeds selected axis")
    shape[axis] = self.k
    hmir.register_dialect(ir.Context.current)
    results = []
    for kind, element in (("value", x.type.element_type), ("index", ir.IntegerType.get_signed(32))):
        results.append(
            hmir.TopKOp(
                ir.RankedTensorType.get(shape, element),
                x,
                ir.Attribute.parse(f"#hmir<top_k_algo {self.algorithm}>"),
                k=self.k,
                axis=axis,
                largest=self.largest,
                sorted=self.sorted,
                return_kind=ir.Attribute.parse(f"#hmir<top_k_return {kind}>"),
            ).result
        )
    return results[0], results[1]
