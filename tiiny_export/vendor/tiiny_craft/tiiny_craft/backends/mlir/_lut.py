"""MLIR implementations for _lut operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir


def _pack_exp_samples(cuts: np.ndarray, exp_scale: float = 1.0) -> ir.Value:
    samples = np.concatenate(
        [np.linspace(a, b, 33, dtype=cuts.dtype)[:-1] for a, b in zip(cuts[1:9], cuts[2:10])] + [cuts[[9, 10, 0]]]
    )
    with np.errstate(over="ignore"):
        values = np.minimum(np.exp(samples * exp_scale), 65504).astype(np.float16)
    scales = (np.array([1] + [32] * 8 + [1], dtype=cuts.dtype) / np.diff(cuts)).astype(np.float16)
    data = ir.DenseElementsAttr.get(np.concatenate((values, scales, cuts.astype(np.float16))))
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(data.type, data).result


def _moe_table(function: object) -> ir.Value:
    cuts = np.array(
        [
            -20.359375,
            -17.0,
            -4.21484375,
            -0.25830078125,
            -0.0081329345703125,
            -0.0003147125244140625,
            0.00749969482421875,
            0.4765625,
            5.359375,
            133.375,
            65504.0,
        ],
        dtype=np.float32,
    )
    samples = np.concatenate(
        [np.linspace(a, b, 33, dtype=np.float32)[:-1] for a, b in zip(cuts[1:9], cuts[2:10])] + [cuts[[9, 10, 0]]]
    )
    values = function(samples).astype(np.float16)
    scales = (np.array([1] + [32] * 8 + [1], dtype=np.float32) / np.diff(cuts)).astype(np.float16)
    data = ir.DenseElementsAttr.get(np.concatenate((values, scales, cuts.astype(np.float16))))
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(data.type, data).result
