"""Shared Craft SDK dataflow and explicit parameter binding builder."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import tiiny_ir as tir

from tiiny_craft import Tensor, TensorTransform, mul, nn, reshape, sub, transpose
from tiiny_craft.ir.debug import readable_ir
from tiiny_craft.weights.registry import BindingRegistry


@dataclass(frozen=True)
class ComponentGraph:
    name: str
    component: str
    program: tir.Program
    registry: BindingRegistry
    inputs: dict[str, tir.TensorSpec]
    outputs: dict[str, tir.TensorSpec]

    @cached_property
    def plan(self) -> tir.ExecutionPlan:
        return tir.capture_program(self.program)

    @cached_property
    def debug_plan(self) -> tir.ExecutionPlan:
        # Semantic debug locations must not enter compiler cache identities.
        with readable_ir():
            return tir.capture_program(self.program)


class GraphBuilder:
    def __init__(
        self,
        bits: int,
        *,
        apply_port_names: bool = True,
        layer_input_format: str | None = None,
    ) -> None:
        if bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        self.bindings = nn.ModelBindings()
        self._apply_port_names = apply_port_names
        self._layer_input_format = layer_input_format

    def stage(
        self,
        model: nn.Module,
        prefix: str = "",
        count: int = 1,
        *,
        repeated: bool = False,
        indices=None,
        parameter_rows=None,
        layer_ports=None,
        native_io: bool = False,
        codegen_backend: Literal["cpp-v2", "llvm", "binary"] | None = None,
    ) -> tir.Stage:
        if indices is None and parameter_rows is None and repeated:
            indices = range(count)
        stage = self.bindings.bind_component(
            model,
            prefix=prefix,
            indices=indices,
            parameter_rows=parameter_rows,
            layer_ports=layer_ports,
        )
        if native_io and codegen_backend is None:
            codegen_backend = "cpp-v2"
        if native_io or codegen_backend is not None:
            return replace(stage, native_io=native_io, codegen_backend=codegen_backend)
        return stage

    def _port_naming(
        self,
        component: str,
        inputs: dict[str, tir.TensorSpec],
        outputs: dict[str, tir.TensorSpec],
        *,
        layer_input_format: str | None = None,
    ) -> tir.PortNaming:
        del component
        return tir.PortNaming(
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            layer_input_format=(
                self._layer_input_format if layer_input_format is None else layer_input_format
            ),
            scratch="sdk_scratch",
        )

    def finish(
        self,
        name: str,
        component: str,
        program: tir.Program,
        inputs: dict[str, tir.TensorSpec],
        outputs: dict[str, tir.TensorSpec],
        *,
        layer_input_format: str | None = None,
    ) -> ComponentGraph:
        if self._apply_port_names and program.dataflow is not None:
            naming = self._port_naming(component, inputs, outputs, layer_input_format=layer_input_format)
            program = replace(program, dataflow=replace(program.dataflow, port_names=naming))
        return ComponentGraph(name, component, program, self.bindings.finish(), inputs, outputs)


FP16_MASK_FLOOR: float = -65504.0


class KeepToAttentionMask(nn.Model):
    """Convert a ``0.0 / 1.0`` keep mask into an additive ``-65504.0 / 0.0`` attention mask."""

    def forward(self, keep: Tensor) -> Tensor:
        return mul(sub(keep, 1.0), -FP16_MASK_FLOOR)


def interleaved_to_half_rotate_proj(heads: int, head_dim: int, in_dim: int) -> tuple[TensorTransform, ...]:
    """Reorder interleaved rotary Q/K projection weights ``[H*D, in]`` into half-rotate layout."""
    return (
        TensorTransform("reshape", (heads, head_dim // 2, 2, in_dim)),
        TensorTransform.transpose(0, 2, 1, 3),
        TensorTransform("reshape", (heads * head_dim, in_dim)),
    )


def interleaved_to_half_rotate_norm(head_dim: int) -> tuple[TensorTransform, ...]:
    """Reorder interleaved rotary Q/K RMSNorm weights ``[D]`` into half-rotate layout."""
    return (
        TensorTransform("reshape", (head_dim // 2, 2)),
        TensorTransform.transpose(1, 0),
        TensorTransform("reshape", (head_dim,)),
    )


def polyphase_conv_transpose1d_transforms(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
) -> tuple[TensorTransform, ...]:
    """Rearrange ConvTranspose1d ``[C_in, C_out, m * S]`` weights into packed ``[C_out * S, C_in, 1, m]``."""
    if kernel_size <= 0 or stride <= 0 or kernel_size % stride:
        raise ValueError(f"Polyphase ConvTranspose1d requires kernel_size % stride == 0, got {kernel_size}/{stride}")
    sub_kernel = kernel_size // stride
    return (
        TensorTransform("reshape", (in_channels, out_channels, sub_kernel, stride)),
        TensorTransform.take(axis=2, indices=tuple(range(sub_kernel - 1, -1, -1))),
        TensorTransform.transpose(1, 3, 0, 2),
        TensorTransform("reshape", (out_channels * stride, in_channels, 1, sub_kernel)),
    )


def polyphase_bias_transforms(out_channels: int, stride: int) -> tuple[TensorTransform, ...]:
    """Repeat each channel bias ``stride`` times to match packed polyphase output channels."""
    return (TensorTransform.take(axis=0, indices=tuple(c for c in range(out_channels) for _ in range(stride))),)


def unpack_polyphase_conv1d(
    packed: Tensor,
    *,
    batch: int,
    out_channels: int,
    conv_len: int,
    stride: int,
) -> Tensor:
    """Unpack ``[B, C_out * S, 1, conv_len]`` polyphase Conv2d output into ``[B, C_out, conv_len * S]``."""
    return reshape(
        transpose(reshape(packed, (batch, out_channels, stride, conv_len)), (0, 1, 3, 2)),
        (batch, out_channels, conv_len * stride),
    )
