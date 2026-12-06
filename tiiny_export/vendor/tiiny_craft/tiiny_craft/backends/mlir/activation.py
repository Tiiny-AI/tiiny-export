"""MLIR implementations for activation operator declarations."""

from __future__ import annotations

from math import fabs, isfinite

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.tensor import f16_shape, shape_of


def lut_activation(x: ir.Value, table: ir.Value, *, kind: str) -> ir.Value:
    if kind not in ("silu", "sigmoid", "softplus", "exp"):
        raise ValueError(f"unsupported LUT activation: {kind}")
    f16_shape(x)
    if f16_shape(table) != (280,):
        raise ValueError("cached-v2 activation tables require 280 FP16 elements")
    xh2.register_dialect(ir.Context.current)
    return xh2.LutOp(x.type, x, table).result


def softmax_exp(x: ir.Value) -> ir.Value:
    from ...ops._lut import _softmax_exp_table

    return lut_activation(x, _softmax_exp_table(), kind="exp")


def _unary(
    x: ir.Value,
    kind: str,
    *,
    alpha: float | None = None,
    gamma: float | None = None,
    approximate: bool | None = None,
) -> ir.Value:
    shape_of(x)
    element = x.type.element_type
    integer = element in tuple(ir.IntegerType.get_signed(width) for width in (8, 16, 32))
    if not (integer and kind in ("abs", "neg", "relu", "sign")):
        f16_shape(x)
    if alpha is not None and (isinstance(alpha, bool) or not isfinite(alpha) or fabs(alpha) > 3.4028234663852886e38):
        raise ValueError("alpha must be finite and representable in FP32")
    if gamma is not None and (isinstance(gamma, bool) or not isfinite(gamma) or fabs(gamma) > 3.4028234663852886e38):
        raise ValueError("gamma must be finite and representable in FP32")
    hmir.register_dialect(ir.Context.current)
    result = hmir.UnaryOp(
        x.type, x, ir.Attribute.parse(f"#hmir<unary {kind}>"), alpha=alpha, gamma=gamma, approximate=approximate
    ).result
    return result


def clip(
    x: ir.Value,
    minimum: ir.Value | int | float | None = None,
    maximum: ir.Value | int | float | None = None,
) -> ir.Value:
    """Clamp with broadcast bounds of the same dtype; crossed bounds select maximum.

    Python scalars use the input dtype without promotion. Integer tensors require
    integer bounds. Outward scalar dtype limits are elided by the frontend.
    Tensor bounds may expand the output shape.
    This broadcast extension uses native Max/Min, including their NaN behavior;
    it does not emulate PyTorch bound propagation.
    """
    from ...ops.binary import _binary

    shape_of(x)
    if x.type.element_type not in (
        ir.F16Type.get(),
        ir.F32Type.get(),
        ir.IntegerType.get_signed(8),
        ir.IntegerType.get_signed(16),
        ir.IntegerType.get_signed(32),
    ):
        raise TypeError("clip supports FP16/FP32 and signed INT8/16/32")
    if minimum is None and maximum is None:
        raise ValueError("clip requires at least one bound")
    element = x.type.element_type
    integer = isinstance(element, ir.IntegerType)
    limit = (
        (1 << (element.width - 1)) if integer else (65504.0 if element == ir.F16Type.get() else 3.4028234663852886e38)
    )
    lower_limit, upper_limit = -limit, limit - 1 if integer else limit
    for bound, operation in ((minimum, hmir.BinaryType.Max), (maximum, hmir.BinaryType.Min)):
        if bound is None:
            continue
        if not isinstance(bound, ir.Value):
            if type(bound) not in (int, float) or (integer and type(bound) is not int):
                raise TypeError("clip scalar bounds require int/float; integer inputs require int, not bool")
            # Match onnx_cvt_clip_op before casting the scalar or emitting Max/Min.
            if (operation == hmir.BinaryType.Max and bound <= lower_limit) or (
                operation == hmir.BinaryType.Min and bound >= upper_limit
            ):
                continue
        x = _binary(x, bound, operation, broadcast=True, saturate=False)
    return x


def pow(x: ir.Value, exponent: int | float) -> ir.Value:
    """Frontend-supported identity/square; other exponents require an explicit LUT.

    The XH2 non-LUT converter repeats squaring for general exponents. Until
    that frontend contract is corrected, do not substitute a craft algorithm.
    """
    f16_shape(x)
    if type(exponent) not in (int, float) or not isfinite(exponent):
        raise ValueError("pow exponent must be a finite scalar")
    if exponent == 1:
        return x
    if exponent == 2:
        return hmir.BinaryOp(x.type, x, x, hmir.BinaryType.Mul).result
    raise NotImplementedError("XH2 non-LUT Pow only exposes identity/square here; use LUT for other exponents")
