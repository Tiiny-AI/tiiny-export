"""tiiny_craft Qwen4-MoE text decoder with Hyper-Connections and Layer-1 PLE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    FlashAttention,
    GDRBlockTriInverse,
    GDRChunkScan,
    GDRRecurrentScan,
    Normalization,
    RoPE,
    SSFPLinear,
    Tensor,
    TensorTransform,
    add,
    concat,
    exp,
    gather,
    matmul,
    mul,
    nn,
    repeat_interleave,
    reshape,
    sigmoid,
    silu,
    softmax,
    sub,
    topk,
    transpose,
)
from tiiny_craft.ops.activation import abs as craft_abs
from tiiny_craft.ops.activation import clip as craft_clip
from tiiny_craft.ops.activation import lut_activation
from tiiny_craft.ops.activation import rsqrt as craft_rsqrt
from tiiny_craft.ops.reduction import reduce_sum
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.ssfp import SSFPLinearWeights


T = TypeVar("T")


def _activation(value: Tensor, kind: str) -> Tensor:
    table = tir.constant(f"model.activation.{kind}", tir.TensorSpec((280,)))
    return lut_activation(value, table, kind=kind)


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class GDNCachePorts(Generic[T]):
    conv: T
    state: T


@dataclass(frozen=True)
class Qwen4MoeCraftConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rotary_dim: int
    mrope_section: tuple[int, int, int]
    tie_word_embeddings: bool
    hidden_act: str
    output_gate_type: str
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    full_attention_interval: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    attention_bias: bool = False
    rope_type: str = "default"
    checkpoint_prefix: str = "model.language_model"

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ple_layer_idx(self) -> int | None:
        return (self.ple_layer_ids[0] - 1) if self.ple_layer_ids else None

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Qwen4MoeCraftConfig":
        import json

        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        text = raw.get("text_config", raw)
        model_type = raw.get("model_type")
        text_type = text.get("model_type")
        if model_type not in ("qwen4_moe", "qwen4_moe_text") or text_type not in ("qwen4_moe_text", "qwen4_moe"):
            raise ValueError(f"{model_dir}: expected a qwen4_moe checkpoint, got {model_type}/{text_type}")
        rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
        partial = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25)))
        rotary_dim = int(int(text["head_dim"]) * partial)
        checkpoint_prefix = "model.language_model" if "text_config" in raw else "model"
        return cls(
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["shared_expert_intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
            vocab_size=int(text["vocab_size"]),
            max_position_embeddings=int(text["max_position_embeddings"]),
            rope_theta=float(rope.get("rope_theta", 10000000.0)),
            rotary_dim=rotary_dim,
            mrope_section=tuple(int(v) for v in rope.get("mrope_section", (11, 11, 10))),
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            hidden_act=str(text.get("hidden_act", "silu")),
            output_gate_type=str(text.get("output_gate_type") or text.get("hidden_act", "sigmoid")),
            layer_types=tuple("full_attention" if lt == "indexed_attention" else lt for lt in text["layer_types"]),
            linear_num_key_heads=int(text["linear_num_key_heads"]),
            linear_num_value_heads=int(text["linear_num_value_heads"]),
            linear_key_head_dim=int(text["linear_key_head_dim"]),
            linear_value_head_dim=int(text["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
            full_attention_interval=int(text.get("full_attention_interval", 4)),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            num_experts=int(text["num_experts"]),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            hc_count=int(text.get("hc_count", 4)),
            hc_lowrank=int(text.get("hc_lowrank", 256)),
            ple_layer_ids=tuple(int(v) for v in (text.get("ple_layer_ids") or ())),
            ple_embed_dim=int(text.get("ple_embed_dim", text["hidden_size"])),
            ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
            ngram_size=int(text.get("ngram_size", 3)),
            attention_bias=bool(text.get("attention_bias", False)),
            rope_type=str(rope.get("rope_type", "default")),
            checkpoint_prefix=checkpoint_prefix,
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems: list[str] = []
        if self.attention_bias:
            problems.append("full attention requires attention_bias=False")
        if self.rope_type != "default":
            problems.append(f"rope_type={self.rope_type!r} requires a different frequency table")
        if self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            problems.append("num_attention_heads must be a multiple of positive num_key_value_heads")
        if self.linear_num_key_heads < 1 or self.linear_num_value_heads % self.linear_num_key_heads:
            problems.append("linear value heads must be a multiple of positive key heads")
        if self.linear_num_value_heads < 16 or self.linear_num_value_heads % 16:
            problems.append("linear value heads must be a positive multiple of 16")
        if self.num_experts < 32 or self.num_experts % 32:
            problems.append("num_experts must be a positive multiple of 32")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            problems.append("num_experts_per_tok must be in [1, num_experts]")
        if self.moe_intermediate_size < 64 or self.moe_intermediate_size % 64:
            problems.append("moe_intermediate_size must be a positive multiple of 64")
        if self.intermediate_size < 64 or self.intermediate_size % 64:
            problems.append("shared_expert_intermediate_size must be a positive multiple of 64")
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}")
        if self.output_gate_type not in ("sigmoid", "silu"):
            problems.append(f"unsupported output_gate_type={self.output_gate_type!r}")
        if self.num_hidden_layers != len(self.layer_types) or self.num_hidden_layers < 1:
            problems.append("layer_types length must match num_hidden_layers")
        if self.hc_count < 1 or self.hc_lowrank < 16 or self.hc_lowrank % 16:
            problems.append("hc_count >= 1 and hc_lowrank divisible by 16 required")
        if len(self.ple_layer_ids) > 1:
            problems.append(f"at most 1 PLE layer is supported, got {self.ple_layer_ids}")
        if self.ple_layer_idx is not None:
            if not 0 <= self.ple_layer_idx < self.num_hidden_layers:
                problems.append("ple_layer_ids out of range")
            elif self.layer_types[self.ple_layer_idx] != "linear_attention":
                problems.append("PLE layer must be a linear_attention layer")
        if self.ple_conv_kernel_size != 4:
            problems.append("only ple_conv_kernel_size=4 is described")
        if self.head_dim % 2 or self.rotary_dim % 2 or self.hidden_size % 64:
            problems.append("head/rotary/hidden alignment is invalid")
        if (self.linear_num_value_heads * self.linear_value_head_dim) % 64:
            problems.append("linear value width must be a multiple of 64")
        if self.linear_conv_kernel_dim != 4:
            problems.append("only linear_conv_kernel_dim=4 is described")
        if not sequence_lengths:
            problems.append("at least one sequence length is required")
        for length in sequence_lengths:
            if length != 1 and (length < 64 or length % 64):
                problems.append("prefill sequence length must be a positive multiple of 64")
            if length > context_length:
                problems.append("sequence length exceeds context")
        if context_length < 64 or context_length % 64:
            problems.append("context_length must be a multiple of 64")
        if problems:
            raise ValueError("unsupported Qwen4-MoE craft export: " + "; ".join(problems))


class Qwen4MoeRMSNorm(nn.RMSNorm):
    """Qwen4 RMSNorm using (1.0 + weight) scaling."""

    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class Qwen4MoeGroupRMSNorm(nn.Module):
    """Exact grouped RMSNorm over ``hc_count`` streams of width ``group_size`` with ``(1 + weight)``."""

    def __init__(self, *, hc_count: int, group_size: int, eps: float) -> None:
        self.hc_count = hc_count
        self.group_size = group_size
        self.norms = nn.ModuleList([nn.RMSNorm(group_size, eps=eps) for _ in range(hc_count)])
        self.set_checkpoint_bindings(
            {
                f"norms.{i}.weight": CheckpointBinding(
                    "weight",
                    transforms=(
                        TensorTransform.narrow(axis=0, start=i * group_size, length=group_size),
                        TensorTransform.add(1),
                    ),
                )
                for i in range(hc_count)
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        g = self.group_size
        streams = [self.norms[i].forward(Slice(2, i * g, (i + 1) * g)(hidden)) for i in range(self.hc_count)]
        return concat(streams, dim=2)


class Qwen4MoeBlockInject(nn.Linear):
    """Small FP16 projection ``(hc_hidden -> hc_count)`` pre-scaled by ``1 / hc_count``."""

    def __init__(self, hc_hidden_size: int, hc_count: int) -> None:
        super().__init__(hc_hidden_size, hc_count, bias=False, precision=None)
        self.weight = nn.Parameter(
            (hc_count, hc_hidden_size),
            binding=CheckpointBinding(
                "weight",
                transforms=(TensorTransform.scale(1.0 / hc_count),),
            ),
        )


class Qwen4MoeGatedResidual(nn.Module):
    """Qwen4MoeTextGatedResidual (Hyper-Connections pre-mix and optional block injection)."""

    def __init__(
        self,
        config: Qwen4MoeCraftConfig,
        *,
        sequence_length: int,
        bits: int,
        use_combine: bool = True,
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.sequence_length = sequence_length
        self.use_combine = use_combine
        hc_hidden = config.hc_hidden_size

        self.hc_norm = Qwen4MoeGroupRMSNorm(
            hc_count=self.hc_count,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.SSFPLinear(hc_hidden, config.hc_lowrank, bits=bits, bias=False)
        self.input_mix_weight_up = nn.SSFPLinear(config.hc_lowrank, hc_hidden, bits=bits, bias=False)
        self.block_inject_weight = Qwen4MoeBlockInject(hc_hidden, self.hc_count) if use_combine else None

    def forward(self, hyper_input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        s = self.sequence_length
        hc, d = self.hc_count, self.hidden_size
        hc_inv = tir.constant("model.hc.inv_count", tir.TensorSpec((1,)))

        normed = self.hc_norm.forward(hyper_input)
        down = mul(self.input_mix_weight_down.forward(normed), hc_inv)
        mix_w = _activation(self.input_mix_weight_up.forward(_activation(down, "silu")), "sigmoid")
        mixed = mul(
            reduce_sum(
                mul(reshape(mix_w, (1, s, hc, d)), reshape(normed, (1, s, hc, d))),
                dim=2,
                keepdim=False,
            ),
            hc_inv,
        )
        if not self.use_combine or self.block_inject_weight is None:
            return mixed

        two = tir.constant("model.hc.two", tir.TensorSpec((1,)))
        inject = mul(_activation(self.block_inject_weight.forward(normed), "sigmoid"), two)
        return mixed, inject

    def combine(self, hyper_input: Tensor, block_out: Tensor, injection_weights: Tensor) -> Tensor:
        s = self.sequence_length
        hc, d = self.hc_count, self.hidden_size
        inj = mul(
            reshape(block_out, (1, s, 1, d)),
            reshape(injection_weights, (1, s, hc, 1)),
        )
        return add(hyper_input, reshape(inj, (1, s, hc * d)))


class Qwen4MoeDilatedConvTail(nn.Module):
    """4-tap dilated causal depthwise convolution (kernel=4, dilation=ngram_size)."""

    def __init__(self, channels: int, sequence_length: int, dilation: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.dilation = dilation
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, padded_hidden: Tensor) -> Tensor:
        weight = self.weight.value()
        s = self.sequence_length
        d = self.dilation
        output = mul(
            Slice(2, 0, s)(padded_hidden),
            reshape(Slice(2, 0, 1)(weight), (1, self.channels, 1)),
        )
        for index in range(1, 4):
            start = index * d
            output = add(
                output,
                mul(
                    Slice(2, start, start + s)(padded_hidden),
                    reshape(Slice(2, index, index + 1)(weight), (1, self.channels, 1)),
                ),
            )
        return output


class Qwen4MoePLEBlock(nn.Module):
    """Qwen4MoeTextPLELayer on-NPU projection, signed-sqrt gating, and dilated conv1d.

    The hashed n-gram embedding lookup runs on CPU (via mmap'd Q4_0 table) and
    supplies ``ple_embedding`` of shape ``(1, s, ple_embed_dim)``.
    """

    def __init__(self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_hidden = config.hc_hidden_size
        self.sequence_length = sequence_length
        self.state_len = config.ple_conv_state_len

        self.key_proj = nn.SSFPLinear(config.ple_embed_dim, self.hc_hidden, bits=bits, bias=False)
        self.value_proj = nn.SSFPLinear(config.ple_embed_dim, self.hidden_size, bits=bits, bias=False)
        self.norm_key = Qwen4MoeGroupRMSNorm(
            hc_count=self.hc_count, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_query = Qwen4MoeGroupRMSNorm(
            hc_count=self.hc_count, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_conv = Qwen4MoeGroupRMSNorm(
            hc_count=self.hc_count, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.conv1d = Qwen4MoeDilatedConvTail(self.hc_hidden, sequence_length, dilation=config.ngram_size)
        self.conv_cache_slice = DynamicSlice(valid_length=self.state_len, axes=2)

    def forward(
        self,
        hyper_input: Tensor,
        ple_embedding: Tensor,
        ple_conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor]:
        s = self.sequence_length
        hc, d = self.hc_count, self.hidden_size
        inv_sqrt_d = tir.constant("model.ple.inv_sqrt_d", tir.TensorSpec((1,)))

        key_normed = reshape(self.norm_key.forward(self.key_proj.forward(ple_embedding)), (1, s, hc, d))
        value = reshape(self.value_proj.forward(ple_embedding), (1, s, 1, d))
        query_normed = reshape(self.norm_query.forward(hyper_input), (1, s, hc, d))

        gate = mul(reduce_sum(mul(key_normed, query_normed), dim=3, keepdim=True), inv_sqrt_d)
        gate = mul(gate, craft_rsqrt(craft_clip(craft_abs(gate), 1e-5, 65504.0)))
        gated_value = reshape(mul(_activation(gate, "sigmoid"), value), (1, s, self.hc_hidden))

        mask_3d = reshape(linear_mask, (1, s, 1))
        gated_normed = mul(self.norm_conv.forward(gated_value), mask_3d)
        gated_value = mul(gated_value, mask_3d)

        cache_input = concat((ple_conv_in, transpose(gated_normed, (0, 2, 1))), dim=2)
        ple_conv_out = self.conv_cache_slice(cache_input, current)
        conv_out = _activation(self.conv1d.forward(cache_input), "silu")
        conv_out = mul(transpose(conv_out, (0, 2, 1)), mask_3d)

        ple_out = add(gated_value, conv_out)
        return add(hyper_input, ple_out), ple_conv_out


class Qwen4MoeStreamExpand(nn.Model):
    """Expand token embeddings ``(1, s, hidden)`` into ``hc_count`` hyper-connection streams."""

    def __init__(self, hc_count: int) -> None:
        self.hc_count = hc_count

    def forward(self, hidden: Tensor) -> Tensor:
        return concat(tuple(hidden for _ in range(self.hc_count)), dim=2)


class Qwen4MoeRope(nn.Model):
    def __init__(self, *, context_length: int, rotary_dim: int, sequence_length: int) -> None:
        self.context_length = context_length
        self.rotary_dim = rotary_dim
        self.sequence_length = sequence_length

    def forward(
        self,
        time_ids: Tensor,
        height_ids: Tensor,
        width_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        half = self.rotary_dim
        cos_table = tir.constant("model.rotary.cos", tir.TensorSpec((self.context_length, half)))
        sin_table = tir.constant("model.rotary.sin", tir.TensorSpec((self.context_length, half)))
        mt = reshape(tir.constant("model.rotary.mask_t", tir.TensorSpec((half,))), (1, 1, half))
        mh = reshape(tir.constant("model.rotary.mask_h", tir.TensorSpec((half,))), (1, 1, half))
        mw = reshape(tir.constant("model.rotary.mask_w", tir.TensorSpec((half,))), (1, 1, half))
        ct = reshape(gather(cos_table, time_ids, dim=0), (1, 1, self.sequence_length, half))
        ch = reshape(gather(cos_table, height_ids, dim=0), (1, 1, self.sequence_length, half))
        cw = reshape(gather(cos_table, width_ids, dim=0), (1, 1, self.sequence_length, half))
        st = reshape(gather(sin_table, time_ids, dim=0), (1, 1, self.sequence_length, half))
        sh = reshape(gather(sin_table, height_ids, dim=0), (1, 1, self.sequence_length, half))
        sw = reshape(gather(sin_table, width_ids, dim=0), (1, 1, self.sequence_length, half))
        cos = add(add(mul(ct, mt), mul(ch, mh)), mul(cw, mw))
        sin = add(add(mul(st, mt), mul(sh, mh)), mul(sw, mw))
        return cos, sin


class Qwen4MoeAttention(nn.Module):
    def __init__(
        self,
        config: Qwen4MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        qkvp_bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.context_length = context_length
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        hidden = config.hidden_size
        self.q_proj = nn.SSFPLinear(hidden, self.num_heads * self.head_dim * 2, bits=bits, bias=False)
        self.k_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.SSFPLinear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.SSFPLinear(self.num_heads * self.head_dim, hidden, bits=bits, bias=False)
        self.q_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        s = self.sequence_length
        h, hd, rd = self.num_heads, self.head_dim, self.rotary_dim
        qg = reshape(self.q_proj.forward(hidden), (1, s, h, 2 * hd))
        query = reshape(Slice(3, 0, hd)(qg), (1, s, h, hd))
        gate = reshape(Slice(3, hd, 2 * hd)(qg), (1, s, h, hd))
        query = self.q_norm.forward(query)
        key = self.k_norm.forward(reshape(self.k_proj(hidden), (1, s, self.num_kv_heads, hd)))
        value = reshape(self.v_proj(hidden), (1, s, self.num_kv_heads, hd))
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        q_rot = self.rope(Slice(3, 0, rd)(query), cos, sin)
        q_pass = Slice(3, rd, hd)(query)
        query = concat((q_rot, q_pass), 3)
        k_rot = self.rope(Slice(3, 0, rd)(key), cos, sin)
        k_pass = Slice(3, rd, hd)(key)
        key = concat((k_rot, k_pass), 3)
        key = self.cache(key, ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)
        context = self.attention(query, key, value, past_seq_length=valid, current_input_length=current)
        context = transpose(context, (0, 2, 1, 3))
        context = mul(context, _activation(gate, "sigmoid"))
        return self.o_proj.forward(reshape(context, (1, s, h * hd)))


class Qwen4MoeDepthwiseConvTail(nn.Module):
    def __init__(self, channels: int, sequence_length: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = self.weight.value()
        output = mul(
            Slice(2, 1, 1 + self.sequence_length)(hidden),
            reshape(Slice(2, 0, 1)(weight), (1, self.channels, 1)),
        )
        for index in range(1, 4):
            output = add(
                output,
                mul(
                    Slice(2, 1 + index, 1 + index + self.sequence_length)(hidden),
                    reshape(Slice(2, index, index + 1)(weight), (1, self.channels, 1)),
                ),
            )
        return output


class Qwen4MoeLinearAttention(nn.Module):
    """GatedDeltaNet with configurable ``output_gate_type`` (``sigmoid`` for Qwen4)."""

    def __init__(
        self,
        config: Qwen4MoeCraftConfig,
        *,
        sequence_length: int,
        bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.output_gate_type = config.output_gate_type
        self.conv_dim = 2 * self.num_k_heads * self.k_dim + self.num_v_heads * self.v_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.SSFPLinear(hidden, self.conv_dim, bits=bits, bias=False)
        self.in_proj_z = nn.SSFPLinear(hidden, self.num_v_heads * self.v_dim, bits=bits, bias=False)
        if self.num_v_heads % 32:
            self.in_proj_ba = nn.Linear(hidden, 2 * self.num_v_heads, bits=bits, bias=False)
            self.set_checkpoint_bindings(
                {
                    "in_proj_ba.weight": CheckpointBinding(
                        ("in_proj_b.weight", "in_proj_a.weight"),
                        transforms=(TensorTransform("concat", (0,)),),
                    ),
                }
            )
        else:
            self.in_proj_b = nn.SSFPLinear(hidden, self.num_v_heads, bits=bits, bias=False)
            self.in_proj_a = nn.SSFPLinear(hidden, self.num_v_heads, bits=bits, bias=False)
        self.out_proj = nn.SSFPLinear(self.num_v_heads * self.v_dim, hidden, bits=bits, bias=False)
        self.conv1d = Qwen4MoeDepthwiseConvTail(self.conv_dim, sequence_length)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)
        if sequence_length == 1:
            self.recurrent_scan = GDRRecurrentScan()
            self.chunk_inverse = None
            self.chunk_scan = None
        else:
            self.recurrent_scan = None
            self.cumsum = SSFPLinear(64, 64, bits=bits)
            self.chunk_inverse = GDRBlockTriInverse(chunk_size=64, block_size=8)
            self.chunk_scan = GDRChunkScan(
                num_chunks=sequence_length // 64,
                num_heads=self.num_v_heads,
                k_head_dim=self.k_dim,
                v_head_dim=self.v_dim,
                chunk_size=64,
            )

    def _gate_projections(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        if self.num_v_heads % 32:
            projected = self.in_proj_ba(hidden)
            return (
                Slice(2, 0, self.num_v_heads)(projected),
                Slice(2, self.num_v_heads, 2 * self.num_v_heads)(projected),
            )
        return self.in_proj_b.forward(hidden), self.in_proj_a.forward(hidden)

    def _decode_forward(
        self,
        hidden: Tensor,
        ports: GDNCachePorts[Tensor],
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        s = 1
        nv, dk, dv = self.num_v_heads, self.k_dim, self.v_dim
        mask = reshape(linear_mask, (1, s, 1))
        hidden = mul(hidden, mask)
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        b, a = self._gate_projections(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = _activation(self.conv1d.forward(cache_input), "silu")
        conv = mul(conv, reshape(linear_mask, (1, 1, s)))
        cache_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = self.num_k_heads * dk
        query = reshape(Slice(2, 0, key_width)(mixed), (1, s, self.num_k_heads, dk))
        key = reshape(Slice(2, key_width, 2 * key_width)(mixed), (1, s, self.num_k_heads, dk))
        value = reshape(Slice(2, 2 * key_width, self.conv_dim)(mixed), (1, s, nv, dv))
        if nv != self.num_k_heads:
            query = repeat_interleave(query, nv // self.num_k_heads, dim=2)
            key = repeat_interleave(key, nv // self.num_k_heads, dim=2)
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(self.norm_l2(query), mask_qkv)
        query = mul(query, tir.constant("model.gdn.chunk_scale", tir.TensorSpec((1,))))
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(_activation(b, "sigmoid"), mask)
        gate = mul(
            mul(exp(reshape(self.A_log.value(), (1, 1, nv))), _activation(add(a, self.dt_bias.value()), "softplus")),
            tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))),
        )
        gate = mul(gate, mask)
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        beta = transpose(beta, (0, 2, 1))
        gate = transpose(gate, (0, 2, 1))
        new_state = self.recurrent_scan(query, key, value, gate, beta, ports.state)
        q_col = reshape(query, (1, nv, dk, 1))
        core = reduce_sum(mul(new_state, q_col), dim=2, keepdim=True)
        core = transpose(core, (0, 2, 1, 3))
        core = mul(self.norm.forward(core), _activation(z, self.output_gate_type))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out, new_state

    def forward(
        self,
        hidden: Tensor,
        ports: GDNCachePorts[Tensor],
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        if self.sequence_length == 1:
            return self._decode_forward(hidden, ports, linear_mask, current)
        s = self.sequence_length
        nv, dk, dv = self.num_v_heads, self.k_dim, self.v_dim
        mask = reshape(linear_mask, (1, s, 1))
        hidden = mul(hidden, mask)
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        b, a = self._gate_projections(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = _activation(self.conv1d.forward(cache_input), "silu")
        conv = mul(conv, reshape(linear_mask, (1, 1, s)))
        cache_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = self.num_k_heads * dk
        query = reshape(Slice(2, 0, key_width)(mixed), (1, s, self.num_k_heads, dk))
        key = reshape(Slice(2, key_width, 2 * key_width)(mixed), (1, s, self.num_k_heads, dk))
        value = reshape(Slice(2, 2 * key_width, self.conv_dim)(mixed), (1, s, nv, dv))
        if nv != self.num_k_heads:
            query = repeat_interleave(query, nv // self.num_k_heads, dim=2)
            key = repeat_interleave(key, nv // self.num_k_heads, dim=2)
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(self.norm_l2(query), mask_qkv)
        query = mul(query, tir.constant("model.gdn.chunk_scale", tir.TensorSpec((1,))))
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(_activation(b, "sigmoid"), mask)
        gate = mul(
            mul(exp(reshape(self.A_log.value(), (1, 1, nv))), _activation(add(a, self.dt_bias.value()), "softplus")),
            tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))),
        )
        gate = mul(gate, mask)
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        beta = transpose(beta, (0, 2, 1))
        gate = transpose(gate, (0, 2, 1))
        nchunks = s // 64
        query = reshape(query, (1, nv, nchunks, 64, dk))
        key = reshape(key, (1, nv, nchunks, 64, dk))
        value = reshape(value, (1, nv, nchunks, 64, dv))
        beta = reshape(beta, (1, nv, nchunks, 64))
        gate = reshape(gate, (1, nv, nchunks, 64))
        g = self.cumsum(
            gate,
            SSFPLinearWeights(
                tir.constant("model.gdn.cumsum.mantissa", tir.TensorSpec((1, 64, 64), "int8")),
                tir.constant("model.gdn.cumsum.scale", tir.TensorSpec((1, 1, 64))),
            ),
        )
        mask_incl = tir.constant("model.gdn.mask_incl", tir.TensorSpec((64, 64)))
        mask_strict = tir.constant("model.gdn.mask_strict", tir.TensorSpec((64, 64)))
        gi = reshape(g, (1, nv, nchunks, 64, 1))
        gj = reshape(g, (1, nv, nchunks, 1, 64))
        decay = mul(_activation(mul(sub(gi, gj), mask_incl), "exp"), mask_incl)
        beta = reshape(beta, (1, nv, nchunks, 64, 1))
        v_beta = mul(value, beta)
        k_beta = mul(key, beta)
        attn = mul(matmul(k_beta, transpose(key, (0, 1, 2, 4, 3))), decay)
        attn = mul(attn, mask_strict)
        attn = mul(attn, tir.constant("model.gdn.minus_one", tir.TensorSpec((1,))))
        eye = tir.constant("model.gdn.eye8", tir.TensorSpec((1 * nv * nchunks * 8, 8, 8)))
        attn = self.chunk_inverse(attn, eye)
        v_new = matmul(attn, v_beta)
        k_cum = matmul(attn, mul(k_beta, reshape(_activation(g, "exp"), (1, nv, nchunks, 64, 1))))
        core = self.chunk_scan(query, key, v_new, k_cum, decay, mask_incl, g, ports.state)
        core = transpose(reshape(core, (1, nv, s, dv)), (0, 2, 1, 3))
        core = mul(self.norm.forward(core), _activation(z, self.output_gate_type))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out


class Qwen4MoeSharedExpert(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Qwen4MoeSharedGate(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.weight = nn.Parameter((1, hidden_size))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = reshape(self.weight.value(), (1, 1, self.hidden_size))
        return sigmoid(reduce_sum(mul(hidden, weight), dim=-1, keepdim=True))


class Qwen4MoeSparseMLP(nn.Module):
    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int, shared_bits: int) -> None:
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bits=bits, bias=False)
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            bits=bits,
            normalize_routing_weights=True,
        )
        experts, width, hidden = config.num_experts, config.moe_intermediate_size, config.hidden_size
        self.experts.set_checkpoint_bindings(
            {
                "gate.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=0, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "up.weight": CheckpointBinding(
                    "gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (experts, 2, width, hidden)),
                        TensorTransform.select(axis=1, start=1, step=2),
                        TensorTransform("reshape", (experts, width, hidden)),
                    ),
                ),
                "down.weight": CheckpointBinding("down_proj"),
            }
        )
        self.shared_expert = Qwen4MoeSharedExpert(config, bits=shared_bits)
        self.shared_expert_gate = Qwen4MoeSharedGate(config.hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        sparse = self.experts(hidden, softmax(self.gate(hidden), dim=-1))
        shared = mul(self.shared_expert(hidden), self.shared_expert_gate(hidden))
        return add(sparse, shared)


class Qwen4MoeFullLayer(nn.Model):
    def __init__(
        self,
        config: Qwen4MoeCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        ffn_bits: int,
        moe_bits: int,
        qkvp_bits: int,
    ) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.self_attn = Qwen4MoeAttention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=bits,
            qkvp_bits=qkvp_bits,
        )
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self,
        hyper: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        mixed, inj = self.attn_hyper_connection.forward(hyper)
        attn_out = self.self_attn.forward(mixed, ports, valid, current, cos, sin)
        hyper = self.attn_hyper_connection.combine(hyper, attn_out, inj)
        mixed, inj = self.mlp_hyper_connection.forward(hyper)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(hyper, mlp_out, inj)


class Qwen4MoeLinearLayer(nn.Model):
    def __init__(
        self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int, ffn_bits: int, moe_bits: int
    ) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.linear_attn = Qwen4MoeLinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self,
        hyper: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor]:
        mixed, inj = self.attn_hyper_connection.forward(hyper)
        attn_out, conv = self.linear_attn.forward(mixed, ports, linear_mask, current)
        hyper = self.attn_hyper_connection.combine(hyper, attn_out, inj)
        mixed, inj = self.mlp_hyper_connection.forward(hyper)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(hyper, mlp_out, inj), conv


class Qwen4MoeLinearDecodeLayer(nn.Model):
    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int, ffn_bits: int, moe_bits: int) -> None:
        self.attn_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.linear_attn = Qwen4MoeLinearAttention(config, sequence_length=1, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self,
        hyper: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        mixed, inj = self.attn_hyper_connection.forward(hyper)
        attn_out, conv, state = self.linear_attn.forward(mixed, ports, linear_mask, current)
        hyper = self.attn_hyper_connection.combine(hyper, attn_out, inj)
        mixed, inj = self.mlp_hyper_connection.forward(hyper)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(hyper, mlp_out, inj), conv, state


class Qwen4MoeLinearPLELayer(nn.Model):
    """Linear-attention layer with Layer-1 PLE injection (prefill)."""

    def __init__(
        self, config: Qwen4MoeCraftConfig, *, sequence_length: int, bits: int, ffn_bits: int, moe_bits: int
    ) -> None:
        self.ple = Qwen4MoePLEBlock(config, sequence_length=sequence_length, bits=bits)
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.linear_attn = Qwen4MoeLinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            config, sequence_length=sequence_length, bits=bits, use_combine=True
        )
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self,
        hyper: Tensor,
        ple_embedding: Tensor,
        ple_conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        hyper, ple_conv_out = self.ple.forward(hyper, ple_embedding, ple_conv_in, linear_mask, current)
        mixed, inj = self.attn_hyper_connection.forward(hyper)
        attn_out, conv = self.linear_attn.forward(mixed, ports, linear_mask, current)
        hyper = self.attn_hyper_connection.combine(hyper, attn_out, inj)
        mixed, inj = self.mlp_hyper_connection.forward(hyper)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(hyper, mlp_out, inj), conv, ple_conv_out


class Qwen4MoeLinearPLEDecodeLayer(nn.Model):
    """Linear-attention layer with Layer-1 PLE injection (decode)."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int, ffn_bits: int, moe_bits: int) -> None:
        self.ple = Qwen4MoePLEBlock(config, sequence_length=1, bits=bits)
        self.attn_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.linear_attn = Qwen4MoeLinearAttention(config, sequence_length=1, bits=bits)
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(config, sequence_length=1, bits=bits, use_combine=True)
        self.mlp = Qwen4MoeSparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

    def forward(
        self,
        hyper: Tensor,
        ple_embedding: Tensor,
        ple_conv_in: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        hyper, ple_conv_out = self.ple.forward(hyper, ple_embedding, ple_conv_in, linear_mask, current)
        mixed, inj = self.attn_hyper_connection.forward(hyper)
        attn_out, conv, state = self.linear_attn.forward(mixed, ports, linear_mask, current)
        hyper = self.attn_hyper_connection.combine(hyper, attn_out, inj)
        mixed, inj = self.mlp_hyper_connection.forward(hyper)
        mlp_out = self.mlp.forward(mixed)
        return self.mlp_hyper_connection.combine(hyper, mlp_out, inj), conv, state, ple_conv_out


class Qwen4MoeHead(nn.Model):
    """Final hyper_connection_mixer (4 streams -> 1 stream) + lm_head."""

    def __init__(self, config: Qwen4MoeCraftConfig, *, bits: int, hc_bits: int) -> None:
        self.hyper_connection_mixer = Qwen4MoeGatedResidual(config, sequence_length=1, bits=hc_bits, use_combine=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        embed_key = f"{config.checkpoint_prefix}.embed_tokens.weight"
        self.set_checkpoint_bindings(
            {
                "lm_head.weight": CheckpointBinding(
                    embed_key if config.tie_word_embeddings else "lm_head.weight",
                    absolute=True,
                ),
            }
        )

    def forward(self, hyper: Tensor, current: Tensor) -> Tensor:
        last = gather(hyper, sub(current, 1), dim=1)
        mixed = self.hyper_connection_mixer.forward(last)
        return self.lm_head.forward(mixed)


class Qwen4MoeShortlistHead(Qwen4MoeHead):
    def forward(self, hyper: Tensor, current: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = super().forward(hyper, current)
        scores, ids = topk(logits, k=32, dim=-1, algorithm="xh2_vp")
        return logits, scores, ids
