"""Krea 2 DiT blocks, rotary tables, text-fusion modules, and windowed graph schedule."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    MaskedAdd,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    concat,
    gather,
    gelu,
    group_matmul,
    matmul,
    mul,
    nn,
    reduce_sum,
    repeat_interleave,
    reshape,
    sigmoid,
    silu,
    slice_tensor,
    softmax,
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
    in_channels: int = 64
    num_layers: int = 28
    attention_head_dim: int = 128
    num_attention_heads: int = 48
    num_key_value_heads: int = 12
    intermediate_size: int = 16384
    timestep_embed_dim: int = 256
    text_hidden_dim: int = 2560
    num_text_layers: int = 12
    text_num_attention_heads: int = 20
    text_num_key_value_heads: int = 20
    text_intermediate_size: int = 6912
    num_layerwise_text_blocks: int = 2
    num_refiner_text_blocks: int = 2
    axes_dims_rope: tuple[int, ...] = (32, 48, 48)
    rope_theta: float = 1000.0
    norm_eps: float = 1e-5

    @property
    def hidden_size(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TransformerConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        if "axes_dims_rope" in values:
            values["axes_dims_rope"] = tuple(int(v) for v in values["axes_dims_rope"])
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.attention_head_dim, self.num_attention_heads, self.num_key_value_heads, self.num_layers) <= 0:
            raise ValueError("Krea 2 transformer dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.attention_head_dim % 64:
            raise ValueError("Krea 2 requires integral GQA and 64-aligned head_dim")
        if len(self.axes_dims_rope) != 3 or sum(self.axes_dims_rope) != self.attention_head_dim:
            raise ValueError("Krea 2 RoPE requires three axes summing to attention_head_dim")
        if self.text_hidden_dim != self.text_num_attention_heads * self.attention_head_dim:
            raise ValueError("Krea 2 text_hidden_dim must equal text_num_attention_heads * attention_head_dim")


@dataclass(frozen=True)
class AxisRopeTable:
    length: int
    width: int
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inverse = 1.0 / (
            self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32, device="cpu") / self.width)
        )
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32, device="cpu"), inverse)
        values = angles.sin() if self.sine else angles.cos()
        return torch.cat((values, values), dim=-1).half().numpy()


class Krea2RMSNorm(nn.Module):
    """Krea 2 RMSNorm uses (1 + weight) scaling."""

    def __init__(self, dim: int, eps: float) -> None:
        self.norm = nn.RMSNorm(dim, eps=eps)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("weight", (TensorTransform.add(1),))})

    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class Krea2SwiGLU(nn.Module):
    def __init__(self, dim: int, intermediate: int, bits: int) -> None:
        self.gate = nn.Linear(dim, intermediate, bits=bits, bias=False)
        self.up = nn.Linear(dim, intermediate, bits=bits, bias=False)
        self.down = nn.Linear(intermediate, dim, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(silu(self.gate(hidden)), self.up(hidden)))


class Krea2Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        batch_size: int,
        seq_len: int,
        eps: float,
        bits: int,
        *,
        use_mask: bool,
    ) -> None:
        self.dim = dim
        self.heads = num_heads
        self.kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.groups = num_heads // num_kv_heads
        self.batch_size = batch_size
        self.seq_len = seq_len

        self.to_q = nn.Linear(dim, num_heads * head_dim, bits=bits, bias=False)
        self.to_k = nn.Linear(dim, num_kv_heads * head_dim, bits=bits, bias=False)
        self.to_v = nn.Linear(dim, num_kv_heads * head_dim, bits=bits, bias=False)
        self.to_gate = nn.Linear(dim, num_heads * head_dim, bits=bits, bias=False)
        self.to_out = nn.Linear(num_heads * head_dim, dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=eps)
        self.norm_k = nn.RMSNorm(head_dim, eps=eps)
        self.masked_add = MaskedAdd() if use_mask else None
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding("to_out.0.weight"),
                "norm_q.weight": CheckpointBinding("norm_q.weight", (TensorTransform.add(1),)),
                "norm_k.weight": CheckpointBinding("norm_k.weight", (TensorTransform.add(1),)),
            }
        )

    def forward(self, hidden: Tensor, mask: Tensor | None = None) -> Tensor:
        b, s = self.batch_size, self.seq_len
        q_normed = self.norm_q(reshape(self.to_q(hidden), (b, s, self.heads, self.head_dim)))
        k_normed = self.norm_k(reshape(self.to_k(hidden), (b, s, self.kv_heads, self.head_dim)))
        value = transpose(reshape(self.to_v(hidden), (b, s, self.kv_heads, self.head_dim)), (0, 2, 1, 3))

        query = mul(transpose(q_normed, (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(k_normed, (0, 2, 3, 1))
        pv_precision = HMFP(8, 8) if self.seq_len % 64 == 0 else None

        if self.groups == 1:
            scores = matmul(query, key, precision=HMFP(8, 8))
        else:
            scores = group_matmul(query, key, self.groups, precision=HMFP(8, 8))
        if self.masked_add is not None:
            assert mask is not None
            scores = self.masked_add(scores, mask)
        probs = softmax(scores, dim=-1)
        if self.groups == 1:
            attended = matmul(probs, value, precision=pv_precision)
        else:
            attended = group_matmul(probs, value, self.groups, precision=pv_precision)

        context = reshape(transpose(attended, (0, 2, 1, 3)), (b, s, self.heads * self.head_dim))
        gated = mul(context, sigmoid(self.to_gate(hidden)))
        return self.to_out(gated)


class LayerwiseTextBlock(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        dim = config.text_hidden_dim
        self.norm1 = Krea2RMSNorm(dim, config.norm_eps)
        self.norm2 = Krea2RMSNorm(dim, config.norm_eps)
        self.attn = Krea2Attention(
            dim,
            config.text_num_attention_heads,
            config.text_num_key_value_heads,
            config.attention_head_dim,
            batch_size=text_length,
            seq_len=config.num_text_layers,
            eps=config.norm_eps,
            bits=bits,
            use_mask=False,
        )
        self.ff = Krea2SwiGLU(dim, config.text_intermediate_size, bits)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden)))
        return add(hidden, self.ff(self.norm2(hidden)))


class TextLayerProjector(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int) -> None:
        self.text_length = text_length
        self.num_layers = config.num_text_layers
        self.dim = config.text_hidden_dim
        self.projector_weight = nn.Parameter((1, 1, self.num_layers, 1))
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "projector_weight": CheckpointBinding(
                    "projector.weight", (TensorTransform("reshape", (1, 1, self.num_layers, 1)),)
                )
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        reshaped = reshape(hidden, (1, self.text_length, self.num_layers, self.dim))
        weighted = mul(reshaped, self.projector_weight.value())
        return reshape(reduce_sum(weighted, dim=2, keepdim=False), (1, self.text_length, self.dim))


class RefinerTextBlock(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        dim = config.text_hidden_dim
        self.norm1 = Krea2RMSNorm(dim, config.norm_eps)
        self.norm2 = Krea2RMSNorm(dim, config.norm_eps)
        self.attn = Krea2Attention(
            dim,
            config.text_num_attention_heads,
            config.text_num_key_value_heads,
            config.attention_head_dim,
            batch_size=1,
            seq_len=text_length,
            eps=config.norm_eps,
            bits=bits,
            use_mask=True,
        )
        self.ff = Krea2SwiGLU(dim, config.text_intermediate_size, bits)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), mask))
        return add(hidden, self.ff(self.norm2(hidden)))


class TimeEmbed(nn.Module):
    def __init__(self, in_dim: int, hidden: int, bits: int) -> None:
        self.linear_1 = nn.Linear(in_dim, hidden, bits=bits, bias=True)
        self.linear_2 = nn.Linear(hidden, hidden, bits=bits, bias=True)

    def forward(self, timestep_embedding: Tensor) -> Tensor:
        projected = gelu(self.linear_1(timestep_embedding), approximate=True)
        return self.linear_2(projected)


class Krea2TimeAndTextPrep(nn.Model):
    def __init__(self, config: TransformerConfig, text_length: int, bits: int) -> None:
        self.config = config
        self.text_length = text_length
        d = config.hidden_size
        self.time_embed = TimeEmbed(config.timestep_embed_dim, d, bits)
        self.time_mod_proj = nn.Linear(d, 6 * d, bits=bits, bias=True)

    def forward(
        self, encoder_hidden_states: Tensor, timestep_embedding: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        temb = self.time_embed(timestep_embedding)
        temb_mod = self.time_mod_proj(gelu(temb, approximate=True))
        text_flat = reshape(
            encoder_hidden_states, (self.text_length, self.config.num_text_layers, self.config.text_hidden_dim)
        )
        return text_flat, temb, temb_mod


class TextInputProjection(nn.Module):
    def __init__(self, in_dim: int, hidden: int, eps: float, bits: int) -> None:
        self.norm = Krea2RMSNorm(in_dim, eps)
        self.linear_1 = nn.Linear(in_dim, hidden, bits=bits, bias=True)
        self.linear_2 = nn.Linear(hidden, hidden, bits=bits, bias=True)

    def forward(self, text: Tensor) -> Tensor:
        projected = gelu(self.linear_1(self.norm(text)), approximate=True)
        return self.linear_2(projected)


class Krea2TextProject(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.txt_in = TextInputProjection(config.text_hidden_dim, config.hidden_size, config.norm_eps, bits)

    def forward(self, text: Tensor) -> Tensor:
        return self.txt_in(text)


class Krea2ImageWindowEntry(nn.Model):
    def __init__(self, config: TransformerConfig, bits: int) -> None:
        self.img_in = nn.Linear(config.in_channels, config.hidden_size, bits=bits, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.img_in(hidden_states)


class Krea2RopeWindow(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, axis_lengths: tuple[int, int, int]) -> None:
        self.config = config
        self.window = window
        self.rope_0_cos = self._axis_table(0, axis_lengths[0], False)
        self.rope_0_sin = self._axis_table(0, axis_lengths[0], True)
        self.rope_1_cos = self._axis_table(1, axis_lengths[1], False)
        self.rope_1_sin = self._axis_table(1, axis_lengths[1], True)
        self.rope_2_cos = self._axis_table(2, axis_lengths[2], False)
        self.rope_2_sin = self._axis_table(2, axis_lengths[2], True)

    def _axis_table(self, axis: int, length: int, sine: bool) -> DerivedConstant:
        width = self.config.axes_dims_rope[axis]
        kind = "sin" if sine else "cos"
        return DerivedConstant(
            f"dit.rope.axis{axis}.{kind}",
            (length, width),
            "float16",
            AxisRopeTable(length, width, self.config.rope_theta, sine),
        )

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        cosines: list[Tensor] = []
        sines: list[Tensor] = []
        tables = (
            (self.rope_0_cos, self.rope_0_sin),
            (self.rope_1_cos, self.rope_1_sin),
            (self.rope_2_cos, self.rope_2_sin),
        )
        for axis, (width, (cos_const, sin_const)) in enumerate(
            zip(self.config.axes_dims_rope, tables, strict=True)
        ):
            indices = reshape(slice_tensor(position_ids, 1, axis, axis + 1), (self.window,))
            cosines.append(slice_tensor(gather(cos_const.value(), indices, dim=0), -1, 0, width // 2))
            sines.append(slice_tensor(gather(sin_const.value(), indices, dim=0), -1, 0, width // 2))
        cos_half = concat(cosines, -1)
        sin_half = concat(sines, -1)
        head_dim = self.config.attention_head_dim
        cos = reshape(concat((cos_half, cos_half), -1), (1, self.window, 1, head_dim))
        sin = reshape(concat((sin_half, sin_half), -1), (1, self.window, 1, head_dim))
        return cos, sin


class Krea2LayerMod(nn.Model):
    def __init__(self, config: TransformerConfig) -> None:
        d = config.hidden_size
        self.scale_shift_table = nn.Parameter((1, 1, 6 * d))
        self._configure_bindings(d)

    def _configure_bindings(self, dim: int) -> None:
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 1, 6 * dim)),)
                )
            }
        )

    def forward(self, temb_mod: Tensor) -> Tensor:
        return add(temb_mod, self.scale_shift_table.value())


class WindowQKVAttention(nn.Module):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        d = config.hidden_size
        self.window = window
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.groups = self.heads // self.kv_heads
        self.head_dim = config.attention_head_dim
        self.to_q = nn.Linear(d, self.heads * self.head_dim, bits=bits, bias=False)
        self.to_k = nn.Linear(d, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.to_v = nn.Linear(d, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        self.rope = RoPE()
        self._configure_bindings(d)

    def _configure_bindings(self, dim: int) -> None:
        q_tf = interleaved_to_half_rotate_proj(self.heads, self.head_dim, dim)
        k_tf = interleaved_to_half_rotate_proj(self.kv_heads, self.head_dim, dim)
        n_tf = (TensorTransform.add(1), *interleaved_to_half_rotate_norm(self.head_dim))
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", q_tf),
                "to_k.weight": CheckpointBinding("to_k.weight", k_tf),
                "norm_q.weight": CheckpointBinding("norm_q.weight", n_tf),
                "norm_k.weight": CheckpointBinding("norm_k.weight", n_tf),
            }
        )

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q_proj = reshape(self.to_q(x), (1, self.window, self.heads, self.head_dim))
        k_proj = reshape(self.to_k(x), (1, self.window, self.kv_heads, self.head_dim))
        v_proj = reshape(self.to_v(x), (1, self.window, self.kv_heads, self.head_dim))
        q_rot = self.rope(self.norm_q(q_proj), cosine, sine)
        k_rot = self.rope(self.norm_k(k_proj), cosine, sine)
        q = mul(transpose(q_rot, (0, 2, 1, 3)), self.head_dim**-0.5)
        k = transpose(k_rot, (0, 2, 1, 3))
        v = transpose(v_proj, (0, 2, 1, 3))
        if self.groups > 1:
            k = repeat_interleave(k, self.groups, dim=1)
            v = repeat_interleave(v, self.groups, dim=1)
        k_packed, v_packed = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k_packed, v_packed


class Krea2WindowQKV(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        d = config.hidden_size
        self.dim = d
        self.norm1 = Krea2RMSNorm(d, config.norm_eps)
        self.attn = WindowQKVAttention(config, window, bits)

    def forward(self, hidden: Tensor, mod: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = self.dim
        prescale = slice_tensor(mod, -1, 0, d)
        preshift = slice_tensor(mod, -1, d, 2 * d)
        x = add(mul(add(prescale, 1.0), self.norm1(hidden)), preshift)
        return self.attn(x, cosine, sine)


class WindowOutAttention(nn.Module):
    def __init__(self, dim: int, bits: int) -> None:
        self.to_gate = nn.Linear(dim, dim, bits=bits, bias=False)
        self.to_out = nn.Linear(dim, dim, bits=bits, bias=False)
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, merged: Tensor, x_attn: Tensor) -> Tensor:
        gated = mul(merged, sigmoid(self.to_gate(x_attn)))
        return self.to_out(gated)


class Krea2WindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        window: int,
        *,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        d = config.hidden_size
        self.dim = d
        self.window = window
        self.norm1 = Krea2RMSNorm(d, config.norm_eps)
        self.norm2 = Krea2RMSNorm(d, config.norm_eps)
        self.attn = WindowOutAttention(d, attention_bits)
        self.ff = Krea2SwiGLU(d, config.intermediate_size, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, mod: Tensor) -> Tensor:
        d = self.dim
        prescale = slice_tensor(mod, -1, 0, d)
        preshift = slice_tensor(mod, -1, d, 2 * d)
        pregate = slice_tensor(mod, -1, 2 * d, 3 * d)
        postscale = slice_tensor(mod, -1, 3 * d, 4 * d)
        postshift = slice_tensor(mod, -1, 4 * d, 5 * d)
        postgate = slice_tensor(mod, -1, 5 * d, 6 * d)

        x_attn = add(mul(add(prescale, 1.0), self.norm1(hidden)), preshift)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.window, d))
        hidden = add(hidden, mul(pregate, self.attn(merged, x_attn)))
        x_ff = add(mul(add(postscale, 1.0), self.norm2(hidden)), postshift)
        return add(hidden, mul(postgate, self.ff(x_ff)))


class Krea2FinalMod(nn.Model):
    def __init__(self, config: TransformerConfig) -> None:
        d = config.hidden_size
        self.scale_shift_table = nn.Parameter((1, 2, d))
        self._configure_bindings(d)

    def _configure_bindings(self, dim: int) -> None:
        self.set_checkpoint_bindings(
            {
                "scale_shift_table": CheckpointBinding(
                    "scale_shift_table", (TensorTransform("reshape", (1, 2, dim)),)
                )
            }
        )

    def forward(self, temb: Tensor) -> tuple[Tensor, Tensor]:
        mod = add(temb, self.scale_shift_table.value())
        return slice_tensor(mod, 1, 0, 1), slice_tensor(mod, 1, 1, 2)


class Krea2WindowFinal(nn.Model):
    def __init__(self, config: TransformerConfig, window: int, bits: int) -> None:
        self.window = window
        d = config.hidden_size
        self.norm = Krea2RMSNorm(d, config.norm_eps)
        self.linear = nn.Linear(d, config.in_channels, bits=bits, bias=True)

    def forward(self, hidden: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        return self.linear(add(mul(add(scale, 1.0), self.norm(hidden)), shift))


def compose_transformer(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    hidden_states: tir.TensorHandle,
    encoder_hidden_states: tir.TensorHandle,
    timestep_embedding: tir.TensorHandle,
    position_ids: tir.TensorHandle,
    encoder_attention_mask: tir.TensorHandle,
    image_attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    active_image_tokens: tir.TensorHandle,
    sample_spec: tir.TensorSpec,
    image_token_capacity: int,
    context_length: int,
    rope_extent: tuple[int, int],
    bits: int,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> tir.TensorHandle:
    """Wire the dynamic active-prefix Krea 2 DiT schedule over explicit workspace buffers."""
    total_tokens = context_length + image_token_capacity
    window = gcd(total_tokens, 512)
    img_window = gcd(image_token_capacity, 512)
    axis_lengths = (1, rope_extent[0], rope_extent[1])
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, head_dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim

    text_flat, temb, temb_mod = graph.call(
        builder.stage(Krea2TimeAndTextPrep(config, context_length, bits)),
        encoder_hidden_states,
        timestep_embedding,
        outputs=3,
    )

    layerwise = builder.stage(
        LayerwiseTextBlock(config, context_length, bits),
        "text_fusion.layerwise_blocks",
        indices=range(config.num_layerwise_text_blocks),
    )
    project = builder.stage(TextLayerProjector(config, context_length), "text_fusion")
    refiner = builder.stage(
        RefinerTextBlock(config, context_length, bits),
        "text_fusion.refiner_blocks",
        indices=range(config.num_refiner_text_blocks),
    )
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, total_tokens)), name="full_mask_workspace")
    copy_stage = builder.stage(CopyHidden())
    graph.call(
        copy_stage,
        encoder_attention_mask,
        outputs=(graph.view(mask_buf, (1, 1, 1, context_length), axis=3, offset=0),),
    )
    with graph.loop(image_token_capacity // img_window) as w_idx:
        graph.call(
            copy_stage,
            graph.view(image_attention_mask, (1, 1, 1, img_window), axis=3, index=w_idx),
            outputs=(graph.view(mask_buf, (1, 1, 1, img_window), axis=3, offset=context_length, index=w_idx),),
        )

    with graph.loop(config.num_layerwise_text_blocks) as layer:
        text_flat = graph.call(layerwise, text_flat, outputs=(text_flat,), layer=layer)
    text = graph.call(project, text_flat, outputs=1)
    with graph.loop(config.num_refiner_text_blocks) as layer:
        text = graph.call(refiner, text, encoder_attention_mask, outputs=(text,), layer=layer)

    state = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, total_tokens, width)), name="residual_workspace")
    cos_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_cos_workspace")
    sin_buf = graph.buffer(tir.TensorSpec((1, total_tokens, 1, head_dim)), name="rope_sin_workspace")

    graph.call(
        builder.stage(Krea2TextProject(config, bits)),
        text,
        outputs=(graph.view(state, (1, context_length, width), axis=1, offset=0),),
    )

    img_entry = builder.stage(Krea2ImageWindowEntry(config, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                img_entry,
                graph.view(hidden_states, (1, img_window, config.in_channels), axis=1, index=w_idx),
                outputs=(graph.view(state, (1, img_window, width), axis=1, offset=context_length, index=w_idx),),
                layer=layer,
            )

    rope_stage = builder.stage(Krea2RopeWindow(config, total_tokens, axis_lengths))
    graph.call(
        rope_stage,
        position_ids,
        outputs=(
            graph.view(cos_buf, (1, total_tokens, 1, head_dim), axis=1, offset=0),
            graph.view(sin_buf, (1, total_tokens, 1, head_dim), axis=1, offset=0),
        ),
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

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        mod_stage = builder.stage(Krea2LayerMod(config), prefix="transformer_blocks", indices=indices)
        qkv_stage = builder.stage(
            Krea2WindowQKV(config, window, attn_bits), prefix="transformer_blocks", indices=indices
        )
        post_stage = builder.stage(
            Krea2WindowPost(config, window, attention_bits=attn_bits, ffn_bits=mlp_bits),
            prefix="transformer_blocks",
            indices=indices,
        )
        mod = graph.call(mod_stage, temb_mod, outputs=1, layer=layer)
        with graph.loop(active_tokens, capacity=total_tokens // window, tile=window) as w_idx:
            graph.call(
                qkv_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                mod,
                graph.view(cos_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                graph.view(sin_buf, (1, window, 1, head_dim), axis=1, index=w_idx),
                outputs=tuple(graph.view(buf, (1, heads, window, head_dim), axis=2, index=w_idx) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            mask_buf,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=total_tokens // window, tile=window) as w_idx:
            graph.call(
                post_stage,
                graph.view(source, (1, window, width), axis=1, index=w_idx),
                graph.view(context, (1, heads, window, head_dim), axis=2, index=w_idx),
                mod,
                outputs=(graph.view(target, (1, window, width), axis=1, index=w_idx),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_layers), state, residual, emit_layer)

    out_scale, out_shift = graph.call(builder.stage(Krea2FinalMod(config), "final_layer"), temb, outputs=2)
    sample_buf = graph.buffer(sample_spec, name="sample")
    out_stage = builder.stage(Krea2WindowFinal(config, img_window, bits), "final_layer")
    with graph.loop(1) as layer:
        with graph.loop(active_image_tokens, capacity=image_token_capacity // img_window, tile=img_window) as w_idx:
            graph.call(
                out_stage,
                graph.view(hidden, (1, img_window, width), axis=1, offset=context_length, index=w_idx),
                out_scale,
                out_shift,
                outputs=(graph.view(sample_buf, (1, img_window, config.in_channels), axis=1, index=w_idx),),
                layer=layer,
            )

    return sample_buf
