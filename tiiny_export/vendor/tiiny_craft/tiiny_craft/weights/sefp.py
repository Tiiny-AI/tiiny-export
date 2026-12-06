"""CPU reference SEFP quantization used by the common SEFP weight path.

Mirrors xhquant's ``sefp_torch`` CPU contract; craft keeps its own copy so
weight processing does not import the xhquant runtime/op registry.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..backends.mlir import sefp as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


def sefp_torch(
    x: torch.Tensor,
    dim: int,
    manbit: int,
    nshare: int = 64,
    return_padded: bool = False,
    keep_bit_for_exp: bool = True,
    round16: bool = False,
    expbit: int = 8,
    assemble: bool = False,
    fix_sub_norm: bool = False,
    max_exp_boost: int = 0,
    inf_as_val: float = 65504.0,
    nan_as_val: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        x (torch.Tensor): Input tensor, supporting FP32 or FP16.
        dim (int): Dimension along which exponents are shared.
        manbit (int): Output mantissa bit width.
        nshare (int, optional, default=64): Elements per shared-exponent group; must be a power of two no larger
            than 1024.
        return_padded (bool, optional, default=False): Whether to return the padded tensor.
        keep_bit_for_exp (bool, optional, default=True): Whether to reserve exponent bits for hardware compatibility.
        round16 (bool, optional, default=False): Hardware implements only 8-bit RNE; set True directly for
            weight quantization.
        expbit (int, optional, default=8): Exponent bit width; currently unused.
    Returns:
        mantissa (torch.Tensor): Quantized mantissa tensor.
        max_exp (torch.Tensor): Maximum shared exponent tensor for each group.
    """
    assert x.dtype in [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ], "Only FP32 and FP16 are supported."
    ori_dtype = x.dtype
    if x.dtype == torch.bfloat16:
        x = x.to(torch.float32)
    FP32 = x.dtype == torch.float32
    assert nshare > 0 and (nshare & (nshare - 1) == 0) and nshare <= 1024, "nshare must be a power of 2 <= 1024."
    # 0. nan,inf inplacereplace
    x = torch.nan_to_num_(x, nan=nan_as_val, posinf=inf_as_val, neginf=-inf_as_val)

    input_shape = x.shape
    if dim < 0:
        dim += x.dim()

    # 1. Padding
    channel = input_shape[dim]
    pad = (nshare - (channel % nshare)) % nshare
    if pad != 0:
        pad_shape = list(input_shape)
        pad_shape[dim] = pad
        padding = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
        x_padded = torch.cat([x, padding], dim=dim)
    else:
        x_padded = x

    # 2. Reshape and Transpose for Triton kernel
    # Move the target dimension to the end
    x_transposed = x_padded.transpose(dim, -1)
    original_transposed_shape = x_transposed.shape
    # Reshape into 2D: (num_groups, nshare)
    x_grouped = x_transposed.reshape(-1, nshare)

    # 3. View as integer
    if FP32:
        x_int = x_grouped.view(torch.int32)
        mask = 0x7F800000
        exp = ((x_int & mask) >> 23) - 127
        mantissa = x_int & 0x007FFFFF
        # mantissa = mantissa | (torch.where(exp != -127, 1 << 23, 0).to(x_int.dtype))
        mantissa = torch.where(exp == -127, mantissa, mantissa + 2 ** (23))
        exp = exp.clip_(min=-126)
        m_bit = 24
    else:
        x_int = x_grouped.view(torch.int16)
        mask = 0x7C00
        exp = ((x_int & mask) >> 10) - 15
        mantissa = x_int & 0x03FF
        mantissa = torch.where(exp == -15, mantissa, mantissa + 1024)
        exp = exp.clip_(min=-14)
        m_bit = 11

    # Shift mantissa until its maximum reaches at least 1024; for fp32 the exponent is already at its limit, so
    # subnormal handling has no effect.
    if fix_sub_norm and not FP32:
        amax = mantissa.amax(dim=-1)
        mask: torch.Tensor = (amax != 0) & (amax < (1 << 23 if FP32 else 1 << 10))
        while mask.any():
            exp[mask] -= 1
            mantissa[mask] <<= 1
            amax[mask] <<= 1
            mask[mask.clone()] &= amax[mask] < (1 << 23 if FP32 else 1 << 10)

    # 4. Share exponent within group
    max_exp = torch.amax(exp, dim=-1, keepdim=True)  # .clip(min=-127 + manbit - 1, max=128 + manbit - 1)
    rshift = max_exp - exp
    if max_exp_boost is not None:
        rshift = rshift + max_exp_boost

    if keep_bit_for_exp:
        if manbit > 7:
            indices = [24, 25, 26, 27, 28, 29, 30, 31, 56, 57, 58, 59, 60, 61, 62, 63]
        else:
            indices = [16, 18, 20, 22, 24, 26, 28, 30, 48, 50, 52, 54, 56, 58, 60, 62]
        rshift[..., indices] += 1

    if manbit > m_bit:  # The requested retained bit width exceeds the original mantissa width.
        mantissa = mantissa << (manbit - m_bit)
    else:
        rshift = rshift + (m_bit - manbit)

    # 5. Rounding
    rshift_for_rounding = rshift.clip(max=30 if FP32 else 14)
    remainder = mantissa & ((1 << rshift_for_rounding) - 1)
    half_ulp = 1 << (rshift_for_rounding - 1)
    greater_than_half = remainder > half_ulp
    equal_to_half = remainder == half_ulp
    pre_rshift = mantissa >> rshift_for_rounding
    if_equal_to_half_and_odd = equal_to_half & ((pre_rshift & 0x1).bool())
    should_round_up = greater_than_half | if_equal_to_half_and_odd
    if not round16:
        is_not_overflow = ~((pre_rshift & 0xFF) == 0xFF)
        should_round_up = should_round_up & is_not_overflow
    final_mantissa = torch.where(
        should_round_up,
        pre_rshift + 1,
        pre_rshift,
    )
    # 6. Signed mantissa
    final_mantissa = torch.where(
        (x_int & (0x8000 if not FP32 else 0x80000000)) != 0,
        -final_mantissa,
        final_mantissa,
    )
    if keep_bit_for_exp:
        final_mantissa[..., indices] = final_mantissa[..., indices].clip(
            -(2 ** (manbit - 1)), 2 ** (manbit - 1) - 1
        )  # These need one fewer bit.
        final_mantissa[..., indices] <<= 1
    max_exp = max_exp - (manbit - 1)
    if max_exp_boost is not None:
        max_exp = max_exp + max_exp_boost
    final_mantissa = final_mantissa.clamp_(min=-(1 << manbit), max=(1 << manbit) - 1)

    if FP32:  # HMFP exponent range is -127 to 128 (encoded as 0 to 255); zero values with exponent below -127.
        max_exp_lt_zero = max_exp < -127
        final_mantissa = torch.where(max_exp_lt_zero, 0, final_mantissa)
        max_exp = torch.where(max_exp_lt_zero, -127, max_exp)

    if assemble:
        final_mantissa = final_mantissa * (2 ** (max_exp.to(x.dtype)))  # use final_mantissa to represent the fp value
    # 7. Reshape and unpad output
    # Reshape mantissa back to the transposed shape
    final_mantissa = final_mantissa.reshape(original_transposed_shape)
    # Transpose back to the padded shape
    final_mantissa = final_mantissa.transpose(dim, -1)
    # Transpose and Reshape exponents
    exp_shape = list(original_transposed_shape)
    exp_shape[-1] = exp_shape[-1] // nshare
    final_exp = max_exp.reshape(exp_shape).transpose(dim, -1)

    if not return_padded:
        if pad > 0:
            slices = [slice(None)] * final_mantissa.dim()
            slices[dim] = slice(0, channel)
            final_mantissa = final_mantissa[tuple(slices)].contiguous()
        if assemble:
            return final_mantissa.to(ori_dtype), final_exp
        else:
            return final_mantissa.to(torch.int8 if manbit <= 7 else torch.int16), final_exp
    else:
        paddleed_shape_list = list(final_mantissa.shape)
        paddleed_shape_list.insert(dim, paddleed_shape_list[dim] // nshare)
        paddleed_shape_list[dim + 1] = nshare
        final_mantissa = final_mantissa.reshape(paddleed_shape_list)
        final_exp = final_exp.unsqueeze(dim + 1)
        if assemble:
            return final_mantissa.to(ori_dtype), final_exp
        else:
            return final_mantissa.to(torch.int8 if manbit <= 7 else torch.int16), final_exp


@dataclass(frozen=True)
class SEFPWeightOperands:
    """Mantissa/exponent pair for a matmul right-hand SEFP weight."""

    mantissa: Tensor
    exponent: Tensor

    def __post_init__(self) -> None:
        from ..ops.tensor_core import shape_of

        mantissa = shape_of(self.mantissa)
        exponent = shape_of(self.exponent)
        if len(mantissa) != 3 or mantissa[1] != 64:
            raise ValueError("SEFP mantissa must be [groups, 64, N]")
        if exponent != (mantissa[0], 1, mantissa[2]):
            raise ValueError("SEFP exponent must be [groups, 1, N]")
        if mantissa[0] * 64 % 64:
            raise ValueError("SEFP groups must produce an aligned K")

    @property
    def source_shape(self) -> tuple[int, int]:
        from ..ops.tensor_core import shape_of

        mantissa = shape_of(self.mantissa)
        return mantissa[0] * 64, mantissa[2]

    @operation(_mlir.lower_sefp)
    def pack(self) -> Tensor: ...
