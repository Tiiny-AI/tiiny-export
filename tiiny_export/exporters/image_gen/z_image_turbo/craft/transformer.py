"""Z-Image DiT config, RoPE tables, refiner/FFN modules, and windowed graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from math import gcd
from typing import Any

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    Gather,
    MaskedAdd,
    OperandBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    softmax,
    tanh,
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
from tiiny_export.exporters.image_gen.z_image_turbo.fp16_weight_scaling import _BASE_FP16_SCALES


@dataclass(frozen=True)
class TransformerConfig:
    dim: int = 3840
    cap_feat_dim: int = 2560
    in_channels: int = 16
    n_heads: int = 30
    n_kv_heads: int = 30
    n_layers: int = 30
    n_refiner_layers: int = 2
    norm_eps: float = 1e-5
    axes_dims: tuple[int, ...] = (32, 48, 48)
    axes_lens: tuple[int, ...] = (1536, 512, 512)
    rope_theta: float = 256.0

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        if config.get("all_patch_size", [2]) != [2] or config.get("all_f_patch_size", [1]) != [1]:
            raise ValueError("only the Turbo spatial-2/temporal-1 patchifier is supported")
        if not config.get("qk_norm", True):
            raise ValueError("Turbo attention requires Q/K normalization")
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        for name in ("axes_dims", "axes_lens"):
            if name in values:
                values[name] = tuple(values[name])
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.dim, self.n_heads, self.n_layers, self.n_refiner_layers) <= 0:
            raise ValueError("transformer dimensions and layer counts must be positive")
        if self.n_heads != self.n_kv_heads or self.dim % self.n_heads:
            raise ValueError("Turbo DiT requires equal query/key head counts dividing dim")
        if len(self.axes_dims) != 3 or len(self.axes_lens) != 3:
            raise ValueError("DiT RoPE requires three axes")
        if sum(self.axes_dims) != self.dim // self.n_heads or any(size <= 0 or size % 2 for size in self.axes_dims):
            raise ValueError("RoPE axis widths must be positive, even and sum to head_dim")
        if self.dim // self.n_heads % 64 or self.in_channels != 16:
            raise ValueError("require 64-aligned head_dim and Turbo's 16 latent channels")

    @property
    def conditioning_dim(self) -> int:
        return min(self.dim, 256)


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


class TransformerAttention(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
    ) -> None:
        self.length = length
        self.dim = config.dim
        self.heads = config.n_heads
        self.width = config.dim // config.n_heads
        self.to_q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_out = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.width, eps=norm_q_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=norm_k_eps)
        self.rope = RoPE()
        self.masked_add = MaskedAdd()
        self._configure_bindings(config.dim)

    def _configure_bindings(self, dim: int) -> None:
        projections = interleaved_to_half_rotate_proj(self.heads, self.width, dim)
        norms = interleaved_to_half_rotate_norm(self.width)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", projections),
                "to_k.weight": CheckpointBinding("to_k.weight", projections),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norms),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norms),
            }
        )

    def forward(self, hidden: Tensor, mask: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        qkv_shape = (1, self.length, self.heads, self.width)
        rope_shape = (1, self.length, 1, self.width)
        q_normed = self.norm_q(reshape(self.to_q(hidden), qkv_shape))
        k_normed = self.norm_k(reshape(self.to_k(hidden), qkv_shape))
        value = transpose(reshape(self.to_v(hidden), qkv_shape), (0, 2, 1, 3))
        cosine_view = reshape(cosine, rope_shape)
        sine_view = reshape(sine, rope_shape)
        query = mul(transpose(self.rope(q_normed, cosine_view, sine_view), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(self.rope(k_normed, cosine_view, sine_view), (0, 2, 3, 1))
        scores = matmul(query, key, precision=HMFP(8, 8))
        probabilities = softmax(self.masked_add(scores, mask), dim=-1)
        attended = matmul(probabilities, value, precision=HMFP(8, 8))
        context = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.dim))
        return self.to_out(context)


class TransformerFFN(nn.Module):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        middle = int(config.dim / 3 * 8)
        self.w1 = nn.Linear(config.dim, middle, bits=bits, bias=False)
        self.w2 = nn.Linear(middle, config.dim, bits=bits, bias=False)
        self.w3 = nn.Linear(config.dim, middle, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = silu(self.w1(hidden))
        projected = self.w3(hidden)
        return self.w2(mul(gated, projected))


class TransformerLayer(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
        attention_norm2_eps: float | None = None,
        ffn_norm2_eps: float | None = None,
    ) -> None:
        self.dim = config.dim
        self.attention_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.attention_norm2 = nn.RMSNorm(
            config.dim, eps=config.norm_eps if attention_norm2_eps is None else attention_norm2_eps
        )
        self.ffn_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm2 = nn.RMSNorm(config.dim, eps=config.norm_eps if ffn_norm2_eps is None else ffn_norm2_eps)
        self.attention = TransformerAttention(
            config,
            length,
            bits if attention_bits is None else attention_bits,
            norm_q_eps=norm_q_eps,
            norm_k_eps=norm_k_eps,
        )
        self.feed_forward = TransformerFFN(config, bits if ffn_bits is None else ffn_bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings({"attention.to_out.weight": CheckpointBinding("attention.to_out.0.weight")})

    def forward(self, hidden: Tensor, mask: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        attended = self.attention(self.attention_norm1(hidden), mask, cosine, sine)
        hidden = add(hidden, self.attention_norm2(attended))
        ff_out = self.feed_forward(self.ffn_norm1(hidden))
        return add(hidden, self.ffn_norm2(ff_out))


def stage_scaled_eps(config: TransformerConfig, prefix: str, count: int) -> dict[str, float]:
    entries = [_BASE_FP16_SCALES[f"{prefix}.{index}"] for index in range(count)]
    return {
        "norm_q_eps": 1e-5 * min(entry[0] for entry in entries) ** 2,
        "norm_k_eps": 1e-5 * min(entry[1] for entry in entries) ** 2,
        "attention_norm2_eps": config.norm_eps * min(entry[3] for entry in entries) ** 2,
        "ffn_norm2_eps": config.norm_eps * min(entry[6] for entry in entries) ** 2,
    }


def _scaled_rows_for_indices(model: nn.Module, prefix: str, indices: Sequence[int]) -> tuple[nn.ParameterBundle, ...]:
    rows = []
    for index in indices:
        block_prefix = f"{prefix}.{index}"
        sq, sk, sv, so, sa, sg, sf, sx = _BASE_FP16_SCALES[block_prefix]
        factors = {
            "attention_norm1.weight": sa,
            "ffn_norm1.weight": sx,
            "attention.to_q.weight": sq / sa,
            "attention.to_k.weight": sk / sa,
            "attention.to_v.weight": sv / sa,
            "attention.to_out.weight": so / sv,
            "feed_forward.w1.weight": 1.0 / sx,
            "feed_forward.w3.weight": sg / sx,
            "feed_forward.w2.weight": sf / sg,
        }
        row = model.weights(logical_prefix=block_prefix, checkpoint_prefix=block_prefix)
        updates = {}
        for item in fields(row):
            binding = getattr(row, item.name)
            operand = OperandBinding.from_recipe(binding.recipe)
            local = operand.parameter.removeprefix(f"{block_prefix}.")
            factor = factors.get(local, 1.0)
            if factor != 1.0:
                checkpoint = replace(
                    operand.checkpoint,
                    transforms=(*operand.checkpoint.transforms, TensorTransform.scale(factor)),
                )
                updates[item.name] = replace(binding, recipe=replace(operand, checkpoint=checkpoint).recipe())
        rows.append(replace(row, **updates) if updates else row)
    return tuple(rows)


class AxisRopeTables(nn.Module):
    def __init__(self, config: TransformerConfig, axis_lengths: tuple[int, ...], length: int) -> None:
        self.axes_dims = config.axes_dims
        self.head_dim = config.dim // config.n_heads
        self.length = length
        self.gather = Gather(0)
        self.cos_0 = DerivedConstant(
            "dit.rope.axis0.cos",
            (axis_lengths[0], config.axes_dims[0]),
            "float16",
            AxisRopeTable(axis_lengths[0], config.axes_dims[0], config.rope_theta, False),
        )
        self.sin_0 = DerivedConstant(
            "dit.rope.axis0.sin",
            (axis_lengths[0], config.axes_dims[0]),
            "float16",
            AxisRopeTable(axis_lengths[0], config.axes_dims[0], config.rope_theta, True),
        )
        self.cos_1 = DerivedConstant(
            "dit.rope.axis1.cos",
            (axis_lengths[1], config.axes_dims[1]),
            "float16",
            AxisRopeTable(axis_lengths[1], config.axes_dims[1], config.rope_theta, False),
        )
        self.sin_1 = DerivedConstant(
            "dit.rope.axis1.sin",
            (axis_lengths[1], config.axes_dims[1]),
            "float16",
            AxisRopeTable(axis_lengths[1], config.axes_dims[1], config.rope_theta, True),
        )
        self.cos_2 = DerivedConstant(
            "dit.rope.axis2.cos",
            (axis_lengths[2], config.axes_dims[2]),
            "float16",
            AxisRopeTable(axis_lengths[2], config.axes_dims[2], config.rope_theta, False),
        )
        self.sin_2 = DerivedConstant(
            "dit.rope.axis2.sin",
            (axis_lengths[2], config.axes_dims[2]),
            "float16",
            AxisRopeTable(axis_lengths[2], config.axes_dims[2], config.rope_theta, True),
        )

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        cos_tables = (self.cos_0, self.cos_1, self.cos_2)
        sin_tables = (self.sin_0, self.sin_1, self.sin_2)
        cosines: list[Tensor] = []
        sines: list[Tensor] = []
        for axis, width in enumerate(self.axes_dims):
            indices = reshape(slice_tensor(position_ids, 1, axis, axis + 1), (self.length,))
            cos_gathered = self.gather(cos_tables[axis].value(), indices)
            sin_gathered = self.gather(sin_tables[axis].value(), indices)
            cosines.append(slice_tensor(cos_gathered, -1, 0, width // 2))
            sines.append(slice_tensor(sin_gathered, -1, 0, width // 2))
        cosine = concat(cosines, -1)
        sine = concat(sines, -1)
        return (
            reshape(concat((cosine, cosine), -1), (1, self.length, 1, self.head_dim)),
            reshape(concat((sine, sine), -1), (1, self.length, 1, self.head_dim)),
        )


class ZImageTimeAndCapEntry(nn.Model):
    def __init__(self, config: TransformerConfig, cap_length: int, axis_lengths: tuple[int, ...], bits: int) -> None:
        self.dim = config.dim
        self.cap_length = cap_length
        self.time_in = nn.Linear(256, 1024, bits=bits)
        self.time_out = nn.Linear(1024, config.conditioning_dim, bits=bits)
        self.cap_norm = nn.RMSNorm(config.cap_feat_dim, eps=config.norm_eps)
        self.cap_embed = nn.Linear(config.cap_feat_dim, config.dim, bits=bits)
        self.rope_tables = AxisRopeTables(config, axis_lengths, cap_length)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "time_in.weight": CheckpointBinding("t_embedder.mlp.0.weight"),
                "time_in.bias": CheckpointBinding("t_embedder.mlp.0.bias"),
                "time_out.weight": CheckpointBinding("t_embedder.mlp.2.weight"),
                "time_out.bias": CheckpointBinding("t_embedder.mlp.2.bias"),
                "cap_norm.weight": CheckpointBinding("cap_embedder.0.weight"),
                "cap_embed.weight": CheckpointBinding("cap_embedder.1.weight"),
                "cap_embed.bias": CheckpointBinding("cap_embedder.1.bias"),
            }
        )

    def forward(
        self, cap_feats: Tensor, cap_position_ids: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        conditioning = self.time_out(silu(self.time_in(timestep)))
        caption = reshape(self.cap_embed(self.cap_norm(cap_feats)), (1, self.cap_length, self.dim))
        cap_cos, cap_sin = self.rope_tables(cap_position_ids)
        return caption, conditioning, cap_cos, cap_sin


class ZImageImageRopeStage(nn.Model):
    def __init__(self, config: TransformerConfig, image_tokens: int, axis_lengths: tuple[int, ...]) -> None:
        self.rope_tables = AxisRopeTables(config, axis_lengths, image_tokens)

    def forward(self, x_position_ids: Tensor) -> tuple[Tensor, Tensor]:
        return self.rope_tables(x_position_ids)


class ZImageImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.dim = config.dim
        self.window = window
        self.image_embed = nn.Linear(64, config.dim, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "image_embed.weight": CheckpointBinding("all_x_embedder.2-1.weight"),
                "image_embed.bias": CheckpointBinding("all_x_embedder.2-1.bias"),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return reshape(self.image_embed(image_tokens), (1, self.window, self.dim))


class ZImageLayerMod(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.modulation = nn.Linear(config.conditioning_dim, 4 * config.dim, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "modulation.weight": CheckpointBinding("adaLN_modulation.0.weight"),
                "modulation.bias": CheckpointBinding("adaLN_modulation.0.bias"),
            }
        )

    def forward(self, conditioning: Tensor) -> Tensor:
        return reshape(self.modulation(conditioning), (1, 1, 4 * self.dim))


class WindowAttentionQKV(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        bits: int,
        *,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
    ) -> None:
        self.window = window
        self.heads = config.n_heads
        self.width = config.dim // config.n_heads
        self.to_q = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_k = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.to_v = nn.Linear(config.dim, config.dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.width, eps=norm_q_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=norm_k_eps)
        self.rope = RoPE()
        self._configure_bindings(config.dim)

    def _configure_bindings(self, dim: int) -> None:
        projections = interleaved_to_half_rotate_proj(self.heads, self.width, dim)
        norms = interleaved_to_half_rotate_norm(self.width)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", projections),
                "to_k.weight": CheckpointBinding("to_k.weight", projections),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norms),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norms),
            }
        )

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv_shape = (1, self.window, self.heads, self.width)
        q_normed = self.norm_q(reshape(self.to_q(x), qkv_shape))
        k_normed = self.norm_k(reshape(self.to_k(x), qkv_shape))
        v = transpose(reshape(self.to_v(x), qkv_shape), (0, 2, 1, 3))
        q = mul(transpose(self.rope(q_normed, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        k = transpose(self.rope(k_normed, cosine, sine), (0, 2, 1, 3))
        return q, k, v


class ZImageWindowQKV(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        bits: int,
        *,
        norm_q_eps: float = 1e-5,
        norm_k_eps: float = 1e-5,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.attention_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.attention = WindowAttentionQKV(
            config,
            window,
            bits,
            norm_q_eps=norm_q_eps,
            norm_k_eps=norm_k_eps,
        )

    def forward(
        self, hidden: Tensor, modulation: Tensor, cosine: Tensor, sine: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        scale_attention = add(slice_tensor(modulation, -1, 0, self.dim), 1.0)
        x = mul(self.attention_norm1(hidden), scale_attention)
        q, k, v = self.attention(x, cosine, sine)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class WindowAttentionOut(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_out = nn.Linear(dim, dim, bits=bits, bias=False)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, context: Tensor) -> Tensor:
        return self.to_out(context)


class ZImageWindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
        attention_norm2_eps: float | None = None,
        ffn_norm2_eps: float | None = None,
    ) -> None:
        self.window = window
        self.dim = config.dim
        self.attention = WindowAttentionOut(config.dim, attention_bits)
        self.attention_norm2 = nn.RMSNorm(
            config.dim, eps=config.norm_eps if attention_norm2_eps is None else attention_norm2_eps
        )
        self.ffn_norm1 = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm2 = nn.RMSNorm(config.dim, eps=config.norm_eps if ffn_norm2_eps is None else ffn_norm2_eps)
        self.feed_forward = TransformerFFN(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor) -> Tensor:
        gate_attention = tanh(slice_tensor(modulation, -1, self.dim, 2 * self.dim))
        scale_mlp = add(slice_tensor(modulation, -1, 2 * self.dim, 3 * self.dim), 1.0)
        gate_mlp = tanh(slice_tensor(modulation, -1, 3 * self.dim, 4 * self.dim))
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, self.dim))
        attended = self.attention(merged)
        hidden = add(hidden, mul(gate_attention, self.attention_norm2(attended)))
        ff = self.feed_forward(mul(self.ffn_norm1(hidden), scale_mlp))
        return add(hidden, mul(gate_mlp, self.ffn_norm2(ff)))


class ZImageOutputScale(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.dim = config.dim
        self.modulation = nn.Linear(config.conditioning_dim, config.dim, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "modulation.weight": CheckpointBinding("adaLN_modulation.1.weight"),
                "modulation.bias": CheckpointBinding("adaLN_modulation.1.bias"),
            }
        )

    def forward(self, conditioning: Tensor) -> Tensor:
        return add(reshape(self.modulation(silu(conditioning)), (1, 1, self.dim)), 1.0)


class ZImageWindowOutput(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        self.norm_final = nn.LayerNorm(config.dim, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(config.dim, 64, bits=bits)

    def forward(self, hidden: Tensor, scale: Tensor) -> Tensor:
        return self.linear(mul(self.norm_final(hidden), scale))


def _stage_with_optional_scaling(
    builder: GraphBuilder,
    model: nn.Module,
    prefix: str,
    indices: Sequence[int],
    *,
    apply_fp16_weight_scaling: bool,
) -> tir.Stage:
    if apply_fp16_weight_scaling:
        return builder.stage(
            model,
            prefix,
            len(indices),
            repeated=True,
            parameter_rows=_scaled_rows_for_indices(model, prefix, indices),
        )
    return builder.stage(model, prefix=prefix, indices=indices)


def _emit_dit_layer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    prefix: str,
    indices: Sequence[int],
    layer: Any,
    source: Any,
    target: Any,
    conditioning: tir.TensorHandle,
    cos_buf: tir.TensorHandle,
    sin_buf: tir.TensorHandle,
    mask_buf: tir.TensorHandle,
    qkv_bufs: tuple[tir.TensorHandle, ...],
    ctx_buf: tir.TensorHandle,
    attention: tir.Stage,
    active_count: tir.TensorHandle,
    total_count: int,
    window: int,
    rope_offset: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
    eps_map: dict[str, float],
    apply_fp16_weight_scaling: bool,
) -> None:
    width = config.dim
    heads = config.n_heads
    head_dim = width // heads
    qkv_shape = (1, heads, total_count, head_dim)
    window_count = total_count // window

    mod_stage = _stage_with_optional_scaling(
        builder,
        ZImageLayerMod(config, bits),
        prefix,
        indices,
        apply_fp16_weight_scaling=apply_fp16_weight_scaling,
    )
    qkv_model = ZImageWindowQKV(
        config,
        window,
        attention_bits,
        norm_q_eps=eps_map.get("norm_q_eps", 1e-5),
        norm_k_eps=eps_map.get("norm_k_eps", 1e-5),
    )
    post_model = ZImageWindowPost(
        config,
        window,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        attention_norm2_eps=eps_map.get("attention_norm2_eps"),
        ffn_norm2_eps=eps_map.get("ffn_norm2_eps"),
    )
    qkv_stage = _stage_with_optional_scaling(
        builder, qkv_model, prefix, indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
    )
    post_stage = _stage_with_optional_scaling(
        builder, post_model, prefix, indices, apply_fp16_weight_scaling=apply_fp16_weight_scaling
    )
    mod = graph.call(mod_stage, conditioning, outputs=1, layer=layer)
    rope_offset_kw = {"offset": rope_offset} if rope_offset else {}
    with graph.loop(active_count, capacity=window_count, tile=window) as w_idx:
        graph.call(
            qkv_stage,
            graph.view(source, (1, window, width), axis=1, index=w_idx),
            mod,
            graph.view(cos_buf, (1, window, 1, head_dim), axis=1, index=w_idx, **rope_offset_kw),
            graph.view(sin_buf, (1, window, 1, head_dim), axis=1, index=w_idx, **rope_offset_kw),
            outputs=tuple(graph.view(buf, (1, heads, window, head_dim), axis=2, index=w_idx) for buf in qkv_bufs),
            layer=layer,
        )
    graph.call(
        attention,
        *qkv_bufs,
        mask_buf,
        active_count,
        outputs=(graph.view(ctx_buf, qkv_shape),),
        layer=layer,
    )
    with graph.loop(active_count, capacity=window_count, tile=window) as w_idx:
        graph.call(
            post_stage,
            graph.view(source, (1, window, width), axis=1, index=w_idx),
            graph.view(ctx_buf, (1, heads, window, head_dim), axis=2, index=w_idx),
            mod,
            outputs=(graph.view(target, (1, window, width), axis=1, index=w_idx),),
            layer=layer,
        )


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    image_tokens: tir.TensorHandle,
    cap_feats: tir.TensorHandle,
    x_position_ids: tir.TensorHandle,
    cap_position_ids: tir.TensorHandle,
    x_attn_mask: tir.TensorHandle,
    cap_attn_mask: tir.TensorHandle,
    timestep: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    predict_spec: tir.TensorSpec,
    image_token_capacity: int,
    context_length: int,
    axis_lengths: tuple[int, ...],
    bits: int,
    attention_bits: int,
    ffn_bits: int,
    apply_fp16_weight_scaling: bool,
) -> tir.TensorHandle:
    """Wire the dynamic active-prefix Z-Image DiT schedule over explicit workspace buffers."""
    total_tokens = context_length + image_token_capacity
    window = gcd(total_tokens, 512)
    img_window = gcd(image_token_capacity, 512)
    width, heads, head_dim = config.dim, config.n_heads, config.dim // config.n_heads

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, total_tokens)), name="joint_mask_workspace")

    cap_entry = builder.stage(ZImageTimeAndCapEntry(config, context_length, axis_lengths, bits))
    cap_hidden, conditioning, cap_cos, cap_sin = graph.call(
        cap_entry, cap_feats, cap_position_ids, timestep, outputs=4
    )

    # Context refiner (2 fixed layers on context_length=512).
    caption_eps = (
        stage_scaled_eps(config, "context_refiner", config.n_refiner_layers) if apply_fp16_weight_scaling else {}
    )
    cap_refiner_model = TransformerLayer(
        config,
        context_length,
        bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        **caption_eps,
    )
    cap_refiner = _stage_with_optional_scaling(
        builder,
        cap_refiner_model,
        "context_refiner",
        range(config.n_refiner_layers),
        apply_fp16_weight_scaling=apply_fp16_weight_scaling,
    )
    with graph.loop(config.n_refiner_layers) as layer:
        cap_hidden = graph.call(
            cap_refiner,
            cap_hidden,
            cap_attn_mask,
            cap_cos,
            cap_sin,
            outputs=(cap_hidden,),
            layer=layer,
        )

    copy_stage = builder.stage(CopyHidden())
    graph.call(copy_stage, cap_hidden, outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),))
    graph.call(copy_stage, cap_cos, outputs=(graph.view(cos_buf, (1, context_length, 1, head_dim), axis=1, offset=0),))
    graph.call(copy_stage, cap_sin, outputs=(graph.view(sin_buf, (1, context_length, 1, head_dim), axis=1, offset=0),))
    graph.call(copy_stage, cap_attn_mask, outputs=(graph.view(mask_buf, (1, 1, 1, context_length), axis=3, offset=0),))

    # Image RoPE gather (whole int32 input avoids tiled-view layout mismatch) + windowed image entry.
    img_rope = builder.stage(ZImageImageRopeStage(config, image_token_capacity, axis_lengths))
    graph.call(
        img_rope,
        x_position_ids,
        outputs=(
            graph.view(cos_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
            graph.view(sin_buf, (1, image_token_capacity, 1, head_dim), axis=1, offset=context_length),
        ),
    )

    img_state = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_refiner_state")
    img_residual = graph.buffer(tir.TensorSpec((1, image_token_capacity, width)), name="img_refiner_residual")
    img_entry = builder.stage(ZImageImageWindowEntry(config, img_window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_entry,
                graph.view(image_tokens, (img_window, 64), axis=0, index=w_idx),
                outputs=(graph.view(img_state, (1, img_window, width), axis=1, index=w_idx),),
                layer=layer,
            )
    # Full mask copy ensures inactive tail stays -65504 in joint_mask_workspace.
    with graph.loop(image_token_capacity // img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(x_attn_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
            outputs=(graph.view(mask_buf, (1, 1, 1, img_window), axis=3, offset=context_length, index=w_idx),),
        )

    # Dynamic noise_refiner (2 layers over active_image_tokens).
    img_qkv_shape = (1, heads, image_token_capacity, head_dim)
    img_qkv = tuple(
        graph.buffer(spec, name=f"noise_{label}", native=True)
        for spec, label in zip(
            qkv_workspace_specs(img_qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    img_ctx = graph.buffer(tir.TensorSpec(img_qkv_shape), name="noise_context")
    attn_tiles, attn_head_tile = preferred_static_attention_config(heads, head_dim, capacity=total_tokens)
    attention = builder.stage(StaticAttentionStage(tiles=attn_tiles, head_tile=attn_head_tile), native_io=True)
    noise_eps = stage_scaled_eps(config, "noise_refiner", config.n_refiner_layers) if apply_fp16_weight_scaling else {}

    def emit_noise_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        _emit_dit_layer(
            builder,
            graph,
            config,
            prefix="noise_refiner",
            indices=indices,
            layer=layer,
            source=source,
            target=target,
            conditioning=conditioning,
            cos_buf=cos_buf,
            sin_buf=sin_buf,
            mask_buf=x_attn_mask,
            qkv_bufs=img_qkv,
            ctx_buf=img_ctx,
            attention=attention,
            active_count=active_image_tokens,
            total_count=image_token_capacity,
            window=img_window,
            rope_offset=context_length,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            eps_map=noise_eps,
            apply_fp16_weight_scaling=apply_fp16_weight_scaling,
        )

    refined_img = append_ping_pong_layers(
        graph, (0, config.n_refiner_layers), img_state, img_residual, emit_noise_layer
    )
    with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(refined_img, (1, img_window, width), axis=1, index=w_idx),
            outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
        )

    # Dynamic joint trunk (30 layers over [caption, image] active_tokens).
    qkv_shape = (1, heads, total_tokens, head_dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"), ("query", "key", "value"), strict=True
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    joint_eps = stage_scaled_eps(config, "layers", config.n_layers) if apply_fp16_weight_scaling else {}

    def emit_joint_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        _emit_dit_layer(
            builder,
            graph,
            config,
            prefix="layers",
            indices=indices,
            layer=layer,
            source=source,
            target=target,
            conditioning=conditioning,
            cos_buf=cos_buf,
            sin_buf=sin_buf,
            mask_buf=mask_buf,
            qkv_bufs=qkv,
            ctx_buf=context,
            attention=attention,
            active_count=active_tokens,
            total_count=total_tokens,
            window=window,
            rope_offset=0,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
            eps_map=joint_eps,
            apply_fp16_weight_scaling=apply_fp16_weight_scaling,
        )

    hidden = append_ping_pong_layers(graph, (0, config.n_layers), state, residual, emit_joint_layer)

    out_scale = graph.call(
        builder.stage(ZImageOutputScale(config, bits), "all_final_layer.2-1"), conditioning, outputs=1
    )
    predict_buf = graph.buffer(predict_spec, name="predict")
    out_stage = builder.stage(ZImageWindowOutput(config, img_window, bits), "all_final_layer.2-1")
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                outputs=(graph.view(predict_buf, (1, img_window, 64), axis=1, index=w_idx),),
                layer=layer,
            )

    return predict_buf
