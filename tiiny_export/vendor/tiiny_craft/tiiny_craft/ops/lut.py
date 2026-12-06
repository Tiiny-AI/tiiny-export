"""Native lookup tables with explicit source or packed table operands."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import lut as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .tensor import concat, slice_tensor
from .tensor_core import f16_shape


@dataclass(frozen=True)
class LUTTable:
    """Source-order FP16 samples [259], cuts [11], reciprocal cell widths [10].

    The caller guarantees finite strictly increasing cuts and corresponding
    samples/scales. Table data can be captured by tiiny_ir; construction only
    inspects metadata. No host payload reads or independent table search occur.
    """

    values: Tensor
    cut_points: Tensor
    scales: Tensor

    def packed(self) -> Tensor:
        if f16_shape(self.values) != (259,) or f16_shape(self.cut_points) != (11,) or f16_shape(self.scales) != (10,):
            raise ValueError("LUTTable requires FP16 values[259], cut_points[11], scales[10]")
        # Native ABI places the leftmost sample after all other samples.
        return concat(
            (slice_tensor(self.values, 0, 1, 259), slice_tensor(self.values, 0, 0, 1), self.scales, self.cut_points), 0
        )


class LUT:
    """FP16 native piecewise lookup; accepts LUTTable or packed FP16 [280].

    Source op_name is descriptive; the supplied table defines the function.
    Domain reduction (e.g. periodic sine inputs) is the caller's responsibility.
    """

    @operation(_mlir.lower_lut)
    def __call__(self, x: Tensor, table: LUTTable | Tensor) -> Tensor: ...
