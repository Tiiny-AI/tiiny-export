"""Static Einstein sums decomposed without an ONNX graph."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..backends.mlir import einsum as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights import HMFP, QuantizationPolicy
from .creation import arange
from .reduction import reduce_sum
from .tensor import gather
from .tensor_core import f16_shape, reshape, transpose


@dataclass(frozen=True)
class _ShapeOperand:
    # opt_einsum 3.3 expands ellipses through operand.shape even in shapes=True
    # mode. Supply metadata objects rather than allocating dummy tensors.
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _Term:
    value: Tensor
    labels: tuple[str, ...]

    def reorder(self, labels: tuple[str, ...]) -> Tensor:
        return (
            self.value if labels == self.labels else transpose(self.value, tuple(self.labels.index(x) for x in labels))
        )

    def reduce(self, removed: set[str]) -> "_Term":
        if not removed:
            return self
        axes = tuple(i for i, label in enumerate(self.labels) if label in removed)
        labels = tuple(label for label in self.labels if label not in removed)
        value = reduce_sum(self.value, axes, keepdim=True)
        shape = tuple(size for size, label in zip(f16_shape(self.value), self.labels) if label not in removed)
        return _Term(reshape(value, shape or (1,)), labels)


def _diagonal(term: _Term) -> _Term:
    """Collapse each repeated label with one Gather over flattened equal axes."""
    original = tuple(dict.fromkeys(term.labels))
    for label in original:
        axes = tuple(i for i, name in enumerate(term.labels) if name == label)
        if len(axes) == 1:
            continue
        shape = f16_shape(term.value)
        size = shape[axes[0]]
        if any(shape[axis] != size for axis in axes):
            raise ValueError("einsum repeated labels within an operand must have equal dimensions")
        extent = size ** len(axes)
        if extent - 1 > 2**31 - 1:
            raise ValueError("einsum diagonal indices exceed INT32")
        remaining = tuple(i for i in range(len(shape)) if i not in axes)
        value = transpose(term.value, remaining + axes)
        value = reshape(value, (*tuple(shape[i] for i in remaining), extent))
        stride = sum(size**i for i in range(len(axes)))
        indices = arange(0, extent, stride)
        value = gather(value, indices, -1)
        term = _Term(value, tuple(term.labels[i] for i in remaining) + (label,))
    return _Term(term.reorder(original), original)


@operation(_mlir._scalar_boundary)
def _scalar_boundary(value: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Keep rank-zero ABI local; existing compute helpers require positive rank."""
    ...


@operation(_mlir._parse)
def _parse(equation: str, operands: Sequence[Tensor]) -> tuple[tuple[_Term, ...], tuple[str, ...]]: ...


@operation(_mlir.einsum)
def einsum(
    equation: str, operands: Sequence[Tensor], *, precision: HMFP | QuantizationPolicy | None = None
) -> Tensor:
    """FP16 static equations, including repeated labels and scalar I/O.

    precision controls contracted MatMul only. Reductions use native FP16 sum;
    Three or more operands use opt_einsum's auto path, as the default frontend
    export does. Planning reads shapes only; no eager tensor evaluation occurs.
    This does not promise bitwise parity with FP32 eager reductions.
    """
    ...


@operation(_mlir._contract)
def _contract(
    left: _Term, right: _Term, output: tuple[str, ...], precision: HMFP | QuantizationPolicy | None
) -> Tensor: ...


@dataclass(frozen=True)
class Einsum:
    equation: str
    precision: HMFP | QuantizationPolicy | None = None

    @operation(_mlir.lower_einsum)
    def __call__(self, operands: Sequence[Tensor]) -> Tensor: ...
