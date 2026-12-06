"""Already-quantized SSFP projection operands; capture belongs to tiiny_ir."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..backends.mlir import ssfp as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@dataclass(frozen=True)
class SSFPLinearWeights:
    """Signed INT8 mantissa [Ci/64,64,Co], FP16 scale [Ci/64,1,Co].

    MoE projections prepend an expert dimension to each operand.
    Mantissas contain unpacked signed 4–8-bit values, stored as INT8.
    Scales must be finite and positive. The producer validates payloads;
    graph construction only checks tensor metadata. Use tir.constant for
    metadata-only capture of each operand and SDK-owned offline conversion.
    """

    mantissa: Tensor
    scale: Tensor
    bias: Tensor | None = None


@operation(_mlir._transform)
def _transform(
    value: Tensor, kind: str, shape: tuple[int, ...], dtype: Any, bits: int | None = None
) -> Tensor: ...


@dataclass(frozen=True)
class PackedSSFPProjection:
    mantissa: Tensor
    exponent: Tensor
    scale: Tensor
    bias: Tensor | None


@operation(_mlir.pack_ssfp_projection)
def pack_ssfp_projection(
    parameters: SSFPLinearWeights,
    in_features: int,
    out_features: int,
    bits: int,
    *,
    experts: int | None = None,
    pack_low_bits: bool = True,
) -> PackedSSFPProjection: ...


@dataclass(frozen=True)
class SSFPExpertWeights:
    """Per-expert gate/down/up projections with leading expert dimension.

    Each projection uses mantissa [E,Ci/64,64,Co], scale [E,Ci/64,1,Co]
    and optional bias [E,Co]. Without gating, gate holds the sole input projection
    and up is absent; logical nn.MoE parameters still name that projection up.
    """

    gate: SSFPLinearWeights
    down: SSFPLinearWeights
    up: SSFPLinearWeights | None = None


@dataclass(frozen=True)
class SSFPConv2dWeights:
    """INT8 [Kh*Kw*ceil(Ci/groups/64),64,Co], FP16 [same,1,Co], optional FP16 [Co] bias.

    Kernel order is Kh,Kw,channel-group. Mantissas are unpacked signed 4–8-bit
    values. Payload validation and offline quantization belong to the producer.
    """

    mantissa: Tensor
    scale: Tensor
    bias: Tensor | None = None


@operation(_mlir.pack_ssfp_conv2d)
def pack_ssfp_conv2d(
    parameters: SSFPConv2dWeights,
    in_channels: int,
    out_channels: int,
    kernel_size: tuple[int, int],
    groups: int,
    bits: int,
) -> Tensor: ...
