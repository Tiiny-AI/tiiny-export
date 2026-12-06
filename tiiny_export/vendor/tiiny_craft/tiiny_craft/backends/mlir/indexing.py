"""MLIR implementations for indexing operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of
from ...ops.tensor import _axis


def _index_shape(indices: ir.Value) -> tuple[int, ...]:
    shape = shape_of(indices)
    if indices.type.element_type != ir.IntegerType.get_signed(32):
        raise ValueError("gather indices must be INT32")
    return shape


def gather_elements(x: ir.Value, indices: ir.Value, dim: int = 0) -> ir.Value:
    """torch.gather-style element selection; output has the indices shape."""
    shape, index_shape = shape_of(x), _index_shape(indices)
    axis = _axis(dim, len(shape))
    if len(shape) != len(index_shape):
        raise ValueError("GatherElements data and indices must have the same rank")
    if any(index > size for d, (size, index) in enumerate(zip(shape, index_shape)) if d != axis):
        raise ValueError("GatherElements indices dimensions must not exceed data outside the gather axis")
    hmir.register_dialect(ir.Context.current)
    return hmir.GatherElementsOp(ir.RankedTensorType.get(index_shape, x.type.element_type), x, indices, axis).result


def gather_nd(x: ir.Value, indices: ir.Value, batch_dims: int = 0) -> ir.Value:
    """Select slices with index tuples; preserve shared leading batch dimensions.

    Uses native GatherND. Coordinates must lie in [-axis_size,axis_size);
    native lowering owns index placement and negative-coordinate handling.
    """
    shape, index_shape = shape_of(x), _index_shape(indices)
    if type(batch_dims) is not int or not 0 <= batch_dims < min(len(shape), len(index_shape)):
        raise ValueError("batch_dims must be an integer smaller than both input ranks")
    if shape[:batch_dims] != index_shape[:batch_dims]:
        raise ValueError("GatherND leading batch dimensions must match")
    depth = index_shape[-1]
    if depth > len(shape) - batch_dims:
        raise ValueError("GatherND index tuple length exceeds non-batch data rank")
    output = (*index_shape[:-1], *shape[batch_dims + depth :])
    if not output:
        raise ValueError("GatherND rank-zero output is not supported by logical tensor helpers")
    hmir.register_dialect(ir.Context.current)
    return hmir.GatherNdOp(
        ir.RankedTensorType.get(output, x.type.element_type), x, indices, batch_dims=batch_dims
    ).result


def batch_gather(x: ir.Value, indices: ir.Value, *, num_logits_to_keep: int = 1) -> ir.Value:
    """xhquant token selection for [batch, sequence, channels] tensors.

    For multiple batches, indices is [batch] or a shared [1] position. For
    batch=1, a vector of positions is allowed. Positions must be in bounds.
    """

    from ...ops.binary import add
    from ...ops.tensor import gather

    if type(num_logits_to_keep) is not int or num_logits_to_keep < 0:
        raise ValueError("num_logits_to_keep must be a nonnegative integer")
    shape = shape_of(x)
    if len(shape) != 3:
        raise ValueError("BatchGather requires [batch, sequence, channels] input")
    batch, sequence, channels = shape
    if num_logits_to_keep == 0 or sequence == 1:
        return x
    index_shape = _index_shape(indices)
    if len(index_shape) != 1 or (batch > 1 and index_shape[0] not in (1, batch)):
        raise ValueError("BatchGather indices must be a vector, with one position per batch or one shared position")
    if batch == 1:
        return gather(x, indices, 1)
    if batch * sequence > 2**31 - 1:
        raise ValueError("BatchGather flattened positions exceed INT32 range")
    hmir.register_dialect(ir.Context.current)
    offset_type = ir.RankedTensorType.get((batch,), ir.IntegerType.get_signed(32))
    offsets = hmir.ConstantOp(
        offset_type,
        ir.DenseElementsAttr.get(np.arange(batch, dtype=np.int32) * sequence, type=offset_type),
    ).result
    positions = add(indices, offsets)
    selected = gather(reshape(x, (batch * sequence, channels)), positions, 0)
    return reshape(selected, (batch, 1, channels))


def lower_gather_elements(self, x: ir.Value, indices: ir.Value) -> ir.Value:
    from ...ops.indexing import gather_elements

    return gather_elements(x, indices, self.dim)


def lower_gather_nd(self, x: ir.Value, indices: ir.Value) -> ir.Value:
    from ...ops.indexing import gather_nd

    return gather_nd(x, indices, self.batch_dims)


def lower_batch_gather(self, x: ir.Value, indices: ir.Value) -> ir.Value:
    from ...ops.indexing import batch_gather

    return batch_gather(x, indices, num_logits_to_keep=self.num_logits_to_keep)
