"""Parameter-owning module interfaces over the explicit craft operators."""

from dataclasses import replace
from typing import Literal

from ..ops.linear import Linear as LinearOp
from ..types import Tensor
from ..weights import HMFP, QuantizationPolicy, SSFPLinearWeights
from .module import Module
from .parameters import OperandLayout, Parameter, ParameterQuantization


class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        precision: HMFP | QuantizationPolicy | None = QuantizationPolicy(),
        source: str | None = None,
        bits: Literal[4, 5, 6, 7, 8] | None = None,
    ) -> None:
        if type(bias) is not bool:
            raise TypeError("Linear bias must be a bool")
        if bits is not None:
            if not isinstance(precision, QuantizationPolicy):
                raise ValueError("bits requires a quantized Linear precision policy")
            precision = replace(precision, weights=replace(precision.weights, bits=bits))
        self._operator = LinearOp(in_features, out_features, precision)
        if isinstance(precision, QuantizationPolicy):
            import tiiny_ir as tir

            aligned_out = (out_features + 31) // 32 * 32
            transform = OperandLayout(
                "ssfp_linear",
                (("bits", precision.weights.bits),),
                (
                    ("mantissa", tir.TensorSpec((in_features // 64, 64, aligned_out), "int8")),
                    ("scale", tir.TensorSpec((in_features // 64, 1, aligned_out))),
                ),
            )
            self.weight = Parameter((out_features, in_features), source=source)
            self._parameter_layouts = {self.weight: transform}
        else:
            self.weight = Parameter((out_features, in_features), source=source)
        self.bias = Parameter((out_features,)) if bias else None

    def quantized_parameters(self) -> tuple[ParameterQuantization, ...]:
        return ()

    def forward(self, x: Tensor) -> Tensor:
        if isinstance(self._operator.precision, QuantizationPolicy):
            mantissa, scale = self.weight.value()
            return self._operator(
                x, SSFPLinearWeights(mantissa, scale, self.bias.value() if self.bias is not None else None)
            )
        return self._operator(x, self.weight.value(), self.bias.value() if self.bias is not None else None)

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class SSFPLinear(Linear):
    """Quantized ``nn.Linear`` shorthand with explicit ``bits`` (an integer from 4 through 8).

    Delegates entirely to ``nn.Linear(..., precision=QuantizationPolicy(), bits=bits)``
    so SSFP linear modules share one unified ``OperandLayout`` and ``CheckpointBinding`` path.
    """

    def __init__(
        self, in_features: int, out_features: int, *, bits: Literal[4, 5, 6, 7, 8] = 4, bias: bool = True
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, precision=QuantizationPolicy(), bits=bits)
