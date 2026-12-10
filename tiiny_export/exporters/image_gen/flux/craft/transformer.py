"""Flux.2 Transformer2DModel config, 4-axis RoPE tables, windowed blocks, and graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    Gather,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import (
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.common.craft.schedule import CopyHidden, append_ping_pong_layers


@dataclass(frozen=True)
class TransformerConfig:
    attention_head_dim: int = 128
    num_attention_heads: int = 24
    num_layers: int = 5
    num_single_layers: int = 20
    in_channels: int = 128
    out_channels: int = 128
    joint_attention_dim: int = 7680
    timestep_guidance_channels: int = 256
    mlp_ratio: float = 3.0
    axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32)
    rope_theta: float = 2000.0
    eps: float = 1e-6

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def mlp_hidden_dim(self) -> int:
        return int(self.inner_dim * self.mlp_ratio)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        if config.get("patch_size", 1) != 1:
            raise ValueError("Flux.2 Craft requires patch_size=1")
        if config.get("guidance_embeds", False):
            raise ValueError("Flux.2 Klein Craft does not use guidance_embeds")
        values = {
            name: config[name] for name in cls.__dataclass_fields__ if name in config and config[name] is not None
        }
        if "axes_dims_rope" in values:
            values["axes_dims_rope"] = tuple(int(v) for v in values["axes_dims_rope"])
        if "out_channels" not in values:
            values["out_channels"] = int(values.get("in_channels", cls.in_channels))
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.attention_head_dim, self.num_attention_heads, self.num_layers, self.num_single_layers) <= 0:
            raise ValueError("Flux.2 transformer dimensions and layer counts must be positive")
        if self.attention_head_dim % 64:
            raise ValueError("Flux.2 attention_head_dim must be divisible by 64")
        if len(self.axes_dims_rope) != 4 or sum(self.axes_dims_rope) != self.attention_head_dim:
            raise ValueError("Flux.2 RoPE requires four axes summing to attention_head_dim")
        if any(width <= 0 or width % 2 for width in self.axes_dims_rope):
            raise ValueError("Flux.2 RoPE axis widths must be positive even integers")
        if self.mlp_hidden_dim % 64 or self.inner_dim % 64:
            raise ValueError("Flux.2 inner_dim and mlp_hidden_dim must be divisible by 64")


@dataclass(frozen=True)
class AxisRopeTable:
    length: int
    width: int
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inverse = 1.0 / (self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32, device="cpu") / self.width))
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32, device="cpu"), inverse)
        values = angles.sin() if self.sine else angles.cos()
        return torch.cat((values, values), dim=-1).half().numpy()


@dataclass(frozen=True)
class TextRopeConstant:
    length: int
    axes_dims: tuple[int, ...]
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        # Text ids are (0, 0, 0, 0..length-1): axes 0..2 have angle 0 (cos=1, sin=0), axis 3 varies with position.
        parts = []
        for axis_idx, width in enumerate(self.axes_dims):
            half = width // 2
            if axis_idx < 3:
                values = (
                    torch.zeros((self.length, half), dtype=torch.float32)
                    if self.sine
                    else torch.ones((self.length, half), dtype=torch.float32)
                )
            else:
                inverse = 1.0 / (self.theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
                angles = torch.outer(torch.arange(self.length, dtype=torch.float32), inverse)
                values = angles.sin() if self.sine else angles.cos()
            parts.append(values)
        half_all = torch.cat(parts, dim=-1)
        return torch.cat((half_all, half_all), dim=-1).half().numpy().reshape(1, self.length, sum(self.axes_dims))


class FluxFeedForward(nn.Module):
    def __init__(self, hidden: int, intermediate: int, bits: int) -> None:
        self.gate_proj = nn.Linear(hidden, intermediate, bits=bits, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bits=bits, bias=False)
        self.linear_out = nn.Linear(intermediate, hidden, bits=bits, bias=False)
        self._configure_bindings(intermediate)

    def _configure_bindings(self, intermediate: int) -> None:
        self.set_checkpoint_bindings(
            {
                "gate_proj.weight": CheckpointBinding(
                    "linear_in.weight", (TensorTransform.narrow(axis=0, start=0, length=intermediate),)
                ),
                "up_proj.weight": CheckpointBinding(
                    "linear_in.weight", (TensorTransform.narrow(axis=0, start=intermediate, length=intermediate),)
                ),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_out(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class FluxTimeAndTextEntry(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.config = config
        self.text_length = text_length
        d = config.inner_dim
        self.time_in = nn.Linear(config.timestep_guidance_channels, d, bits=bits, bias=False)
        self.time_out = nn.Linear(d, d, bits=bits, bias=False)
        self.mod_img = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_txt = nn.Linear(d, 6 * d, bits=bits, bias=False)
        self.mod_single = nn.Linear(d, 3 * d, bits=bits, bias=False)
        self.context_embedder = nn.Linear(config.joint_attention_dim, d, bits=bits, bias=False)
        self._configure_bindings()
        self.text_cos = DerivedConstant(
            f"dit.rope.text.cos.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, False),
        )
        self.text_sin = DerivedConstant(
            f"dit.rope.text.sin.{text_length}",
            (1, text_length, config.attention_head_dim),
            "float16",
            TextRopeConstant(text_length, config.axes_dims_rope, config.rope_theta, True),
        )

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_1.weight"),
                "time_out.weight": CheckpointBinding("time_guidance_embed.timestep_embedder.linear_2.weight"),
                "mod_img.weight": CheckpointBinding("double_stream_modulation_img.linear.weight"),
                "mod_txt.weight": CheckpointBinding("double_stream_modulation_txt.linear.weight"),
                "mod_single.weight": CheckpointBinding("single_stream_modulation.linear.weight"),
            }
        )

    def forward(
        self, prompt_embeds: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        d = self.config.inner_dim
        hd = self.config.attention_head_dim
        temb = self.time_out(silu(self.time_in(timestep)))
        temb_silu = silu(temb)
        mod_img = reshape(self.mod_img(temb_silu), (1, 1, 6 * d))
        mod_txt = reshape(self.mod_txt(temb_silu), (1, 1, 6 * d))
        mod_single = reshape(self.mod_single(temb_silu), (1, 1, 3 * d))
        encoder_hidden = self.context_embedder(prompt_embeds)
        txt_cos = reshape(self.text_cos.value(), (1, self.text_length, 1, hd))
        txt_sin = reshape(self.text_sin.value(), (1, self.text_length, 1, hd))
        return encoder_hidden, temb, mod_img, mod_txt, mod_single, txt_cos, txt_sin


class AxisRopeLookup(nn.Module):
    def __init__(self, axis: int, length: int, width: int, theta: float, image_tokens: int) -> None:
        self.axis = axis
        self.half_width = width // 2
        self.image_tokens = image_tokens
        self.cos = DerivedConstant(
            f"dit.rope.axis{axis}.cos",
            (length, width),
            "float16",
            AxisRopeTable(length, width, theta, False),
        )
        self.sin = DerivedConstant(
            f"dit.rope.axis{axis}.sin",
            (length, width),
            "float16",
            AxisRopeTable(length, width, theta, True),
        )
        self.gather = Gather(0)

    def forward(self, latent_ids: Tensor) -> tuple[Tensor, Tensor]:
        indices = reshape(slice_tensor(latent_ids, 2, self.axis, self.axis + 1), (self.image_tokens,))
        cos = slice_tensor(self.gather(self.cos.value(), indices), -1, 0, self.half_width)
        sin = slice_tensor(self.gather(self.sin.value(), indices), -1, 0, self.half_width)
        return cos, sin


class FluxImageRopeStage(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        image_tokens: int,
        axis_lengths: tuple[int, int, int, int],
    ) -> None:
        self.config = config
        self.image_tokens = image_tokens
        self.axes = nn.ModuleList(
            AxisRopeLookup(axis, axis_lengths[axis], width, config.rope_theta, image_tokens)
            for axis, width in enumerate(config.axes_dims_rope)
        )

    def forward(self, latent_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines: list[Tensor] = []
        sines: list[Tensor] = []
        for axis_lookup in self.axes:
            cos_axis, sin_axis = axis_lookup(latent_ids)
            cosines.append(cos_axis)
            sines.append(sin_axis)
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        hd = self.config.attention_head_dim
        cos = reshape(concat((cos_half, cos_half), -1), (1, self.image_tokens, 1, hd))
        sin = reshape(concat((sin_half, sin_half), -1), (1, self.image_tokens, 1, hd))
        return cos, sin


class FluxImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.x_embedder = nn.Linear(config.in_channels, config.inner_dim, bits=bits, bias=False)

    def forward(self, latent: Tensor) -> Tensor:
        return self.x_embedder(latent)


class FluxDualTextAttention(nn.Module):
    def __init__(self, config: TransformerConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.add_q_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.add_k_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.add_v_proj = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.norm_added_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_added_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.rope = RoPE()
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        self.set_checkpoint_bindings(
            {
                "add_q_proj.weight": CheckpointBinding("add_q_proj.weight", proj_tf),
                "add_k_proj.weight": CheckpointBinding("add_k_proj.weight", proj_tf),
                "norm_added_q.weight": CheckpointBinding("norm_added_q.weight", norm_tf),
                "norm_added_k.weight": CheckpointBinding("norm_added_k.weight", norm_tf),
            }
        )

    def forward(self, normed: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.length, self.heads, self.head_dim)
        q = self.norm_added_q(reshape(self.add_q_proj(normed), shape))
        k = self.norm_added_k(reshape(self.add_k_proj(normed), shape))
        v = transpose(reshape(self.add_v_proj(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(self.rope(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(self.rope(k, cos, sin), (0, 2, 1, 3))
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k_packed, v_packed


class FluxDualTextQKV(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.dim = config.inner_dim
        self.norm1_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxDualTextAttention(config, text_length, bits)

    def forward(
        self, encoder_hidden: Tensor, mod_txt: Tensor, cos: Tensor, sin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = slice_tensor(mod_txt, -1, 0, d)
        scale = slice_tensor(mod_txt, -1, d, 2 * d)
        normed = add(mul(add(scale, 1.0), self.norm1_context(encoder_hidden)), shift)
        return self.attn(normed, cos, sin)


class FluxDualImageAttention(nn.Module):
    def __init__(self, config: TransformerConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.to_q = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.to_k = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.to_v = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.rope = RoPE()
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", proj_tf),
                "to_k.weight": CheckpointBinding("to_k.weight", proj_tf),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
            }
        )

    def forward(self, normed: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.length, self.heads, self.head_dim)
        q = self.norm_q(reshape(self.to_q(normed), shape))
        k = self.norm_k(reshape(self.to_k(normed), shape))
        v = transpose(reshape(self.to_v(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(self.rope(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(self.rope(k, cos, sin), (0, 2, 1, 3))
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k_packed, v_packed


class FluxDualImageWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.dim = config.inner_dim
        self.norm1 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxDualImageAttention(config, window, bits)

    def forward(self, hidden: Tensor, mod_img: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = slice_tensor(mod_img, -1, 0, d)
        scale = slice_tensor(mod_img, -1, d, 2 * d)
        normed = add(mul(add(scale, 1.0), self.norm1(hidden)), shift)
        return self.attn(normed, cos, sin)


class FluxDualTextOutAttention(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_add_out = nn.Linear(dim, dim, bits=bits, bias=False)

    def forward(self, attended: Tensor) -> Tensor:
        return self.to_add_out(attended)


class FluxDualTextPost(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.text_length = text_length
        self.dim = config.inner_dim
        self.attn = FluxDualTextOutAttention(self.dim, attention_bits)
        self.norm2_context = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.ff_context = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_bits)

    def forward(self, encoder_hidden: Tensor, context: Tensor, mod_txt: Tensor) -> Tensor:
        d = self.dim
        gate_msa = slice_tensor(mod_txt, -1, 2 * d, 3 * d)
        shift_mlp = slice_tensor(mod_txt, -1, 3 * d, 4 * d)
        scale_mlp = slice_tensor(mod_txt, -1, 4 * d, 5 * d)
        gate_mlp = slice_tensor(mod_txt, -1, 5 * d, 6 * d)
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.text_length, d))
        encoder_hidden = add(encoder_hidden, mul(gate_msa, self.attn(attended)))
        normed = add(mul(self.norm2_context(encoder_hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(encoder_hidden, mul(gate_mlp, self.ff_context(normed)))


class FluxDualImageOutAttention(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_out = nn.Linear(dim, dim, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, attended: Tensor) -> Tensor:
        return self.to_out(attended)


class FluxDualImageWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.inner_dim
        self.attn = FluxDualImageOutAttention(self.dim, attention_bits)
        self.norm2 = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.ff = FluxFeedForward(self.dim, config.mlp_hidden_dim, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, mod_img: Tensor) -> Tensor:
        d = self.dim
        gate_msa = slice_tensor(mod_img, -1, 2 * d, 3 * d)
        shift_mlp = slice_tensor(mod_img, -1, 3 * d, 4 * d)
        scale_mlp = slice_tensor(mod_img, -1, 4 * d, 5 * d)
        gate_mlp = slice_tensor(mod_img, -1, 5 * d, 6 * d)
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(gate_msa, self.attn(attended)))
        normed = add(mul(self.norm2(hidden), add(scale_mlp, 1.0)), shift_mlp)
        return add(hidden, mul(gate_mlp, self.ff(normed)))


class FluxSingleAttentionQKV(nn.Module):
    def __init__(self, config: TransformerConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.head_dim = config.attention_head_dim
        self.dim = config.inner_dim
        self.to_q = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.to_k = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.to_v = nn.Linear(self.dim, self.dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.rope = RoPE()
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        proj_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, self.dim)
        norm_tf = interleaved_to_half_rotate_norm(self.head_dim)
        d = self.dim
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=0, length=d), *proj_tf)
                ),
                "to_k.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=d, length=d), *proj_tf)
                ),
                "to_v.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=2 * d, length=d),)
                ),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_tf),
            }
        )

    def forward(self, normed: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.length, self.heads, self.head_dim)
        q = self.norm_q(reshape(self.to_q(normed), shape))
        k = self.norm_k(reshape(self.to_k(normed), shape))
        v = transpose(reshape(self.to_v(normed), shape), (0, 2, 1, 3))
        q = mul(transpose(self.rope(q, cos, sin), (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(self.rope(k, cos, sin), (0, 2, 1, 3))
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k_packed, v_packed


class FluxSingleWindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.dim = config.inner_dim
        self.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxSingleAttentionQKV(config, window, bits)

    def forward(self, hidden: Tensor, mod_single: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        shift = slice_tensor(mod_single, -1, 0, d)
        scale = slice_tensor(mod_single, -1, d, 2 * d)
        normed = add(mul(add(scale, 1.0), self.norm(hidden)), shift)
        return self.attn(normed, cos, sin)


class FluxSingleAttentionPost(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.mlp_gate_proj = nn.Linear(dim, mlp_dim, bits=ffn_bits, bias=False)
        self.mlp_up_proj = nn.Linear(dim, mlp_dim, bits=ffn_bits, bias=False)
        self.to_out = nn.Linear(dim + mlp_dim, dim, bits=attention_bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        d, m = self.dim, self.mlp_dim
        self.set_checkpoint_bindings(
            {
                "mlp_gate_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d, length=m),)
                ),
                "mlp_up_proj.weight": CheckpointBinding(
                    "to_qkv_mlp_proj.weight", (TensorTransform.narrow(axis=0, start=3 * d + m, length=m),)
                ),
            }
        )

    def forward(self, normed: Tensor, attended: Tensor) -> Tensor:
        mlp_hidden = mul(silu(self.mlp_gate_proj(normed)), self.mlp_up_proj(normed))
        return self.to_out(concat((attended, mlp_hidden), -1))


class FluxSingleWindowPost(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, *, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.dim = config.inner_dim
        self.norm = nn.LayerNorm(self.dim, eps=config.eps, elementwise_affine=False)
        self.attn = FluxSingleAttentionPost(
            self.dim, config.mlp_hidden_dim, attention_bits=attention_bits, ffn_bits=ffn_bits
        )

    def forward(self, hidden: Tensor, context: Tensor, mod_single: Tensor) -> Tensor:
        d = self.dim
        shift = slice_tensor(mod_single, -1, 0, d)
        scale = slice_tensor(mod_single, -1, d, 2 * d)
        gate = slice_tensor(mod_single, -1, 2 * d, 3 * d)
        normed = add(mul(add(scale, 1.0), self.norm(hidden)), shift)
        attended = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        return add(hidden, mul(gate, self.attn(normed, attended)))


class FluxNormOutLinear(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.linear = nn.Linear(dim, 2 * dim, bits=bits, bias=False)

    def forward(self, temb: Tensor) -> Tensor:
        return self.linear(silu(temb))


class FluxFinalMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.inner_dim
        self.norm_out = FluxNormOutLinear(self.dim, bits)

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        d = self.dim
        emb = self.norm_out(temb)
        scale = reshape(slice_tensor(emb, -1, 0, d), (1, 1, d))
        shift = reshape(slice_tensor(emb, -1, d, 2 * d), (1, 1, d))
        return scale, shift


class FluxNormOut(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class FluxWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.norm_out = FluxNormOut(config.inner_dim, config.eps)
        self.proj_out = nn.Linear(config.inner_dim, config.out_channels, bits=bits, bias=False)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        modulated = add(mul(self.norm_out(hidden), add(scale, 1.0)), shift)
        return self.proj_out(modulated)


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    latent: tir.TensorHandle,
    prompt_embeds: tir.TensorHandle,
    timestep: tir.TensorHandle,
    latent_ids: tir.TensorHandle,
    additive_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    predict_spec: tir.TensorSpec,
    image_token_capacity: int,
    context_length: int,
    img_window: int,
    joint_window: int,
    rope_extent: tuple[int, int],
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Wire the windowed dynamic-prefix Flux.2 DiT schedule over explicit workspace buffers."""
    total_tokens = context_length + image_token_capacity
    qw = joint_window
    pw = joint_window
    axis_lengths = (11, max(1, int(rope_extent[0])), max(1, int(rope_extent[1])), context_length)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.inner_dim, config.num_attention_heads, config.attention_head_dim

    txt_state = graph.buffer(tir.TensorSpec((1, context_length, width)), name="txt_workspace")
    txt_residual = graph.buffer(tir.TensorSpec((1, context_length, width)), name="txt_residual")
    img_state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_workspace")
    img_residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_residual")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")

    entry_txt = builder.stage(FluxTimeAndTextEntry(config, context_length, bits))
    _, temb, mod_img, mod_txt, mod_single, _, _ = graph.call(
        entry_txt,
        prompt_embeds,
        timestep,
        outputs=(
            graph.view(txt_state, (1, context_length, width), axis=1, offset=0),
            "temb",
            "mod_img",
            "mod_txt",
            "mod_single",
            graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
        ),
    )

    img_rope = builder.stage(FluxImageRopeStage(config, image_token_capacity, axis_lengths))
    graph.call(
        img_rope,
        latent_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
        ),
    )

    entry_img = builder.stage(FluxImageWindowEntry(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                entry_img,
                graph.view(latent, (1, img_window, config.in_channels), axis=1, index=w_idx),
                outputs=(graph.view(img_state, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    qkv_shape = (1, heads, total_tokens, head_dim)
    q_spec, k_spec, v_spec = qkv_workspace_specs(qkv_shape, kv_precision="hmfp8")
    qkv = (
        graph.buffer(q_spec, name="query", native=True),
        graph.buffer(k_spec, name="key", native=True),
        graph.buffer(v_spec, name="value", native=True),
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=total_tokens)
    attention = builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)

    def emit_dual_layer(
        src_img: tir.TensorHandle,
        dst_img: tir.TensorHandle,
        src_txt: tir.TensorHandle,
        dst_txt: tir.TensorHandle,
        indices: Sequence[int],
        layer: tir.TensorHandle,
    ) -> None:
        txt_qkv = builder.stage(
            FluxDualTextQKV(config, context_length, attn_bits), prefix="transformer_blocks", indices=indices
        )
        img_qkv = builder.stage(
            FluxDualImageWindowQKV(config, img_window, attn_bits), prefix="transformer_blocks", indices=indices
        )
        txt_post = builder.stage(
            FluxDualTextPost(config, context_length, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        img_post = builder.stage(
            FluxDualImageWindowPost(config, img_window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        graph.call(
            txt_qkv,
            graph.view(src_txt, (1, context_length, width), axis=1, offset=0),
            mod_txt,
            graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),
            outputs=tuple(graph.view(buf, (1, heads, context_length, head_dim), axis=2, offset=0) for buf in qkv),
            layer=layer,
        )
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_qkv,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                mod_img,
                graph.view(cos_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                graph.view(sin_buf, (1, img_window, 1, head_dim), axis=1, offset=context_length, index=w_idx),
                outputs=tuple(
                    graph.view(buf, (1, heads, img_window, head_dim), axis=2, offset=context_length, index=w_idx)
                    for buf in qkv
                ),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            additive_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        graph.call(
            txt_post,
            graph.view(src_txt, (1, context_length, width), axis=1, offset=0),
            graph.view(context, (1, heads, context_length, head_dim), axis=2, offset=0),
            mod_txt,
            outputs=(graph.view(dst_txt, (1, context_length, width), axis=1, offset=0),),
            layer=layer,
        )
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_post,
                graph.view(src_img, (1, img_window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, img_window, head_dim), axis=2, offset=context_length, index=w_idx),
                mod_img,
                outputs=(graph.view(dst_img, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    dual_pairs = config.num_layers // 2
    if dual_pairs:
        with graph.loop(dual_pairs) as layer:
            emit_dual_layer(img_state, img_residual, txt_state, txt_residual, range(0, dual_pairs * 2, 2), layer)
            emit_dual_layer(img_residual, img_state, txt_residual, txt_state, range(1, dual_pairs * 2, 2), layer)
    dual_img, dual_txt = img_state, txt_state
    if config.num_layers % 2:
        with graph.loop(1) as layer:
            emit_dual_layer(img_state, img_residual, txt_state, txt_residual, (config.num_layers - 1,), layer)
        dual_img, dual_txt = img_residual, txt_residual

    # Join [text, image] into ping-pong single-stream workspaces.
    joint_state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="joint_workspace")
    joint_residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="joint_residual")
    copy_stage = builder.stage(CopyHidden())
    graph.call(
        copy_stage,
        graph.view(dual_txt, (1, context_length, width), axis=1, offset=0),
        outputs=(graph.view(joint_state, (1, context_length, width), axis=1, offset=0),),
    )
    with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(dual_img, (1, img_window, width), axis=1, index=w_idx),
            outputs=(graph.view(joint_state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
        )

    def emit_single_layer(
        source: tir.TensorHandle, target: tir.TensorHandle, indices: Sequence[int], layer: tir.TensorHandle
    ) -> None:
        qkv_stage = builder.stage(
            FluxSingleWindowQKV(config, qw, attn_bits), prefix="single_transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            FluxSingleWindowPost(config, pw, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="single_transformer_blocks",
            indices=indices,
        )
        with graph.loop(active_tokens, capacity=total_tokens // qw, tile=qw) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, qw, width), axis=1, index=w_idx),
                mod_single,
                graph.view(cos_buf, (1, qw, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, qw, 1, head_dim), axis=1, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, qw, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            additive_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=total_tokens // pw, tile=pw) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, pw, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, pw, head_dim), axis=2, index=w_idx),
                mod_single,
                outputs=(graph.view(target, (1, pw, width), axis=1, index=w_idx),),
                layer=layer,
            )

    joint_hidden = append_ping_pong_layers(
        graph, (0, config.num_single_layers), joint_state, joint_residual, emit_single_layer
    )

    out_scale, out_shift = graph.call(builder.stage(FluxFinalMod(config, bits)), temb, outputs=2)
    predict_buf = graph.buffer(predict_spec, name="predict")
    out_stage = builder.stage(FluxWindowOutput(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(joint_hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                out_shift,
                outputs=(graph.view(predict_buf, (1, img_window, config.out_channels), axis=1, index=w_idx),),
                layer=layer,
            )

    return predict_buf
