"""MLIR implementations for einsum operator declarations."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from math import prod
from typing import TYPE_CHECKING

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import f16_shape, reshape
from ...ops._validation import _precision
from ...ops.binary import mul
from ...ops.matmul import MatMul
from ...ops.shape import expand
from ...weights import HMFP, QuantizationPolicy


if TYPE_CHECKING:
    from ...ops.einsum import _Term


def _scalar_boundary(value: ir.Value, shape: tuple[int, ...]) -> ir.Value:
    """Keep rank-zero ABI local; existing compute helpers require positive rank."""
    hmir.register_dialect(ir.Context.current)
    output = ir.RankedTensorType.get(shape, ir.F16Type.get())
    return hmir.ReshapeOp(output, value, shape).result


def _parse(equation: str, operands: Sequence[ir.Value]) -> tuple[tuple[_Term, ...], tuple[str, ...]]:
    from ...ops.einsum import _diagonal, _Term

    if not isinstance(equation, str):
        raise TypeError("einsum equation must be a string")
    equation = equation.replace(" ", "")
    parts = equation.split("->")
    if len(parts) > 2:
        raise ValueError("einsum equation has multiple arrows")
    inputs = parts[0].split(",")
    if len(inputs) != len(operands) or not operands:
        raise ValueError("einsum requires nonempty operands matching the equation")
    shapes = tuple(
        () if isinstance(value.type, ir.RankedTensorType) and value.type.rank == 0 else f16_shape(value)
        for value in operands
    )
    for value in operands:
        if value.type.element_type != ir.F16Type.get() or value.type.encoding is not None:
            raise ValueError("einsum requires unpacked FP16 tensors")
    ellipsis_ranks: list[int] = []
    for term, shape in zip(inputs, shapes):
        if not re.fullmatch(r"[a-zA-Z]*(?:\.\.\.[a-zA-Z]*)?", term):
            raise ValueError("einsum input labels must be ASCII letters with at most one ellipsis")
        letters = term.replace("...", "")
        rank = len(shape) - len(letters)
        if rank < 0 or ("..." not in term and rank != 0):
            raise ValueError("einsum input rank does not match its labels")
        ellipsis_ranks.append(rank)
    ellipsis = tuple(f"@{i}" for i in range(max(ellipsis_ranks)))
    terms: list[_Term] = []
    for text, rank, value in zip(inputs, ellipsis_ranks, operands):
        if "..." in text:
            before, after = text.split("...")
            labels = (*before, *(ellipsis[-rank:] if rank else ()), *after)
        else:
            labels = tuple(text)
        terms.append(_Term(_scalar_boundary(value, (1,)) if value.type.rank == 0 else value, labels))
    counts = Counter(label for term in terms for label in term.labels)
    if len(parts) == 1:
        output = ellipsis + tuple(
            sorted(label for label, count in counts.items() if count == 1 and not label.startswith("@"))
        )
    else:
        text = parts[1]
        if not re.fullmatch(r"[a-zA-Z]*(?:\.\.\.[a-zA-Z]*)?", text):
            raise ValueError("invalid einsum output labels")
        if "..." in text:
            before, after = text.split("...")
            output = (*before, *ellipsis, *after)
        else:
            output = tuple(text)
    if len(set(output)) != len(output) or any(label not in counts for label in output):
        raise ValueError("einsum output labels must be unique and occur in the inputs")
    return tuple(_diagonal(term) for term in terms), output


def einsum(
    equation: str, operands: Sequence[ir.Value], *, precision: HMFP | QuantizationPolicy | None = None
) -> ir.Value:
    """FP16 static equations, including repeated labels and scalar I/O.

    precision controls contracted MatMul only. Reductions use native FP16 sum;
    Three or more operands use opt_einsum's auto path, as the default frontend
    export does. Planning reads shapes only; no eager tensor evaluation occurs.
    This does not promise bitwise parity with FP32 eager reductions.
    """
    from ...ops.einsum import _ShapeOperand, _Term

    _precision(precision)
    terms, output = _parse(equation, operands)
    sizes: dict[str, int] = {}
    for term in terms:
        for label, size in zip(term.labels, f16_shape(term.value)):
            previous = sizes.get(label, 1)
            if previous != size and previous != 1 and size != 1:
                raise ValueError(f"einsum label {label!r} has incompatible dimensions {previous} and {size}")
            sizes[label] = max(previous, size)
    if len(terms) == 1:
        term = terms[0].reduce(set(terms[0].labels) - set(output))
        result = term.reorder(output)
        return result if output else _scalar_boundary(result, ())
    if len(terms) == 2:
        path = ((0, 1),)
    else:
        import opt_einsum

        planned, _ = opt_einsum.contract_path(
            equation, *(_ShapeOperand(tuple(value.type.shape)) for value in operands), optimize="auto"
        )
        path = tuple(tuple(pair) for pair in planned)
    pending = list(terms)
    for pair in path:
        if len(pair) != 2:
            raise NotImplementedError("einsum requires pairwise frontend contractions")
        left_index, right_index = pair
        left, right = pending[left_index], pending[right_index]
        pending = [term for index, term in enumerate(pending) if index not in pair]
        needed = set(output)
        for future in pending:
            needed.update(future.labels)
        labels = tuple(dict.fromkeys(left.labels + right.labels))
        retained = tuple(label for label in labels if label in needed)
        pending.append(_Term(_contract(left, right, retained, precision), retained))
    result = pending[0].reorder(output)
    return result if output else _scalar_boundary(result, ())


def _contract(
    left: _Term,
    right: _Term,
    output: tuple[str, ...],
    precision: HMFP | QuantizationPolicy | None,
) -> ir.Value:
    # Use this pair's dimensions: a future operand may expand a singleton label.
    from ...ops.einsum import _Term

    sizes: dict[str, int] = {}
    for term in (left, right):
        for label, size in zip(term.labels, f16_shape(term.value)):
            sizes[label] = max(sizes.get(label, 1), size)
    left = left.reduce(set(left.labels) - set(right.labels) - set(output))
    right = right.reduce(set(right.labels) - set(left.labels) - set(output))
    contracted = tuple(label for label in left.labels if label in right.labels and label not in output)
    if not contracted:

        def align(term: _Term) -> ir.Value:
            present = tuple(label for label in output if label in term.labels)
            value = term.reorder(present) if term.labels else term.value
            source_sizes = dict(zip(term.labels, f16_shape(term.value)))
            return reshape(value, tuple(source_sizes.get(label, 1) for label in output) or (1,))

        return mul(align(left), align(right))
    batch = tuple(label for label in output if label in left.labels and label in right.labels)
    rows = tuple(label for label in output if label in left.labels and label not in batch)
    cols = tuple(label for label in output if label in right.labels and label not in batch)

    def matrix(term: _Term, first: tuple[str, ...], second: tuple[str, ...]) -> ir.Value:
        order = batch + first + second
        value = term.reorder(order)
        source_sizes = dict(zip(term.labels, f16_shape(term.value)))
        # Expand contracted singleton axes before flattening; batch broadcasting
        # remains implicit in MatMul and does not need an explicit Tile.
        shape = tuple(source_sizes[label] if label in batch else sizes[label] for label in order)
        if f16_shape(value) != shape:
            value = expand(value, shape)
        return reshape(value, (*shape[: len(batch)], prod(sizes[x] for x in first), prod(sizes[x] for x in second)))

    value = MatMul(precision=precision)(matrix(left, rows, contracted), matrix(right, contracted, cols))
    order = batch + rows + cols
    value = reshape(value, tuple(sizes[label] for label in order) or (1,))
    return _Term(value, order).reorder(output)


def lower_einsum(self, operands: Sequence[ir.Value]) -> ir.Value:
    from ...ops.einsum import einsum

    return einsum(self.equation, operands, precision=self.precision)
