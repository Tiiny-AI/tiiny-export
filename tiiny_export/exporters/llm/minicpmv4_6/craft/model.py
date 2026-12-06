"""tiiny_craft MiniCPM-V4.6 text decoder (prefill first)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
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
    constant,
    exp,
    gather,
    matmul,
    mul,
    nn,
    repeat_interleave,
    reshape,
    sigmoid,
    silu,
    softplus,
    sub,
    transpose,
)
from tiiny_craft.ops.reduction import reduce_sum
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.ssfp import SSFPLinearWeights


T = TypeVar("T")


@dataclass(frozen=True)
class CachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class GDNCachePorts(Generic[T]):
    conv: T
    state: T


@dataclass(frozen=True)
class MiniCPMV46CraftConfig:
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
    tie_word_embeddings: bool
    hidden_act: str
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    full_attention_interval: int

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "MiniCPMV46CraftConfig":
        from transformers import Qwen3_5TextConfig

        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if raw.get("model_type") != "minicpmv4_6":
            raise ValueError("expected MiniCPM-V4.6 model_type='minicpmv4_6'")
        text_raw = raw.get("text_config", {})
        if text_raw.get("model_type") != "qwen3_5_text":
            raise ValueError("MiniCPM-V4.6 requires a dense qwen3_5_text backbone")
        if text_raw.get("attention_bias", False) or not text_raw.get("attn_output_gate", True):
            raise ValueError("MiniCPM-V4.6 requires bias-free attention with its output gate")
        text = Qwen3_5TextConfig.from_dict(text_raw)
        rope = getattr(text, "rope_parameters", None)
        if not isinstance(rope, dict):
            rope = dict(getattr(text, "rope_scaling", None) or {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError("MiniCPM-V4.6 currently describes default RoPE only")
        rotary_dim = int(text.head_dim * float(rope.get("partial_rotary_factor", 1.0)))
        return cls(
            hidden_size=int(text.hidden_size),
            intermediate_size=int(text.intermediate_size),
            num_hidden_layers=int(text.num_hidden_layers),
            num_attention_heads=int(text.num_attention_heads),
            num_key_value_heads=int(text.num_key_value_heads),
            head_dim=int(text.head_dim),
            rms_norm_eps=float(text.rms_norm_eps),
            vocab_size=int(text.vocab_size),
            max_position_embeddings=int(text.max_position_embeddings),
            rope_theta=float(rope.get("rope_theta", 10000000.0)),
            rotary_dim=rotary_dim,
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", getattr(text, "tie_word_embeddings", False))),
            hidden_act=str(getattr(text, "hidden_act", "silu")),
            layer_types=tuple(getattr(text, "layer_types", ())),
            linear_num_key_heads=int(text.linear_num_key_heads),
            linear_num_value_heads=int(text.linear_num_value_heads),
            linear_key_head_dim=int(text.linear_key_head_dim),
            linear_value_head_dim=int(text.linear_value_head_dim),
            linear_conv_kernel_dim=int(text.linear_conv_kernel_dim),
            full_attention_interval=int(getattr(text, "full_attention_interval", 4)),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems: list[str] = []
        for name in (
            "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads", "num_key_value_heads",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
        ):
            if getattr(self, name) < 1:
                problems.append(f"{name} must be positive")
        if self.num_key_value_heads > 0 and self.num_attention_heads % self.num_key_value_heads:
            problems.append("attention heads must be a multiple of key/value heads")
        if self.linear_num_key_heads > 0 and self.linear_num_value_heads % self.linear_num_key_heads:
            problems.append("linear value heads must be a multiple of linear key heads")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            problems.append("rope_theta must be finite and positive")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            problems.append("rms_norm_eps must be finite and positive")
        if self.hidden_act != "silu":
            problems.append(f"hidden_act={self.hidden_act!r}")
        if self.num_hidden_layers < 4 or self.num_hidden_layers % 4:
            problems.append("num_hidden_layers must be a positive multiple of four")
        if self.num_hidden_layers != len(self.layer_types):
            problems.append("layer_types length must match num_hidden_layers")
        if self.full_attention_interval != 4 or any(
            expected != self.layer_types[index]
            for index, expected in enumerate(
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(len(self.layer_types))
            )
        ):
            problems.append("only the 3 linear + 1 full pattern is described")
        if self.rotary_dim != 64:
            problems.append("only rotary_dim=64 is described")
        if (
            self.head_dim < self.rotary_dim or self.head_dim % 64
            or self.hidden_size % 64 or self.intermediate_size % 64
        ):
            problems.append("head/rotary/hidden alignment is invalid")
        if (self.linear_num_value_heads * self.linear_value_head_dim) % 64:
            problems.append("linear value width must be a multiple of 64")
        if self.linear_conv_kernel_dim != 4:
            problems.append("only conv kernel 4 is described")
        if not sequence_lengths:
            problems.append("at least one sequence length is required")
        for length in sequence_lengths:
            if length != 1 and (length < 64 or length % 64):
                problems.append("prefill sequence length must be a positive multiple of 64; decode is 1")
            if length > context_length:
                problems.append("sequence length exceeds context")
        if context_length < 64 or context_length % 64:
            problems.append("context_length must be a multiple of 64")
        if problems:
            raise ValueError("unsupported MiniCPM-V4.6 craft export: " + "; ".join(problems))


class MiniCPMV46RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class MiniCPMV46Rope(nn.Model):
    def __init__(self, config: MiniCPMV46CraftConfig, *, context_length: int, sequence_length: int) -> None:
        from .weights import RopeTable

        self.sequence_length = sequence_length
        self.rotary_dim = config.rotary_dim
        shape = (context_length, config.rotary_dim)
        self.cos_table = DerivedConstant("model.rotary.cos", shape, "float16", RopeTable(config, context_length, "cos"))
        self.sin_table = DerivedConstant("model.rotary.sin", shape, "float16", RopeTable(config, context_length, "sin"))

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        shape = (1, 1, self.sequence_length, self.rotary_dim)
        return (
            reshape(gather(self.cos_table.value(), position_ids, dim=0), shape),
            reshape(gather(self.sin_table.value(), position_ids, dim=0), shape),
        )


class MiniCPMV46Attention(nn.Module):
    def __init__(
        self,
        config: MiniCPMV46CraftConfig,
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
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim * 2, bits=bits, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bits=bits, bias=False)
        self.q_norm = MiniCPMV46RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = MiniCPMV46RMSNorm(self.head_dim, eps=config.rms_norm_eps)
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
        context = mul(context, sigmoid(gate))
        return self.o_proj.forward(reshape(context, (1, s, h * hd)))


class MiniCPMV46DepthwiseConvTail(nn.Module):
    """Match the ONNX wrapper's four-tap Slice/Mul/Add convolution tail."""

    def __init__(self, channels: int, sequence_length: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = constant(self.weight.value())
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


class MiniCPMV46LinearAttention(nn.Module):
    """GatedDeltaNet prefill; state is updated in place by the native chunk scan."""

    def __init__(
        self,
        config: MiniCPMV46CraftConfig,
        *,
        sequence_length: int,
        bits: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.conv_dim = 2 * self.num_k_heads * self.k_dim + self.num_v_heads * self.v_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bits=bits, bias=False)
        self.in_proj_z = nn.Linear(hidden, self.num_v_heads * self.v_dim, bits=bits, bias=False)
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
            self.in_proj_b = nn.Linear(hidden, self.num_v_heads, bits=bits, bias=False)
            self.in_proj_a = nn.Linear(hidden, self.num_v_heads, bits=bits, bias=False)
        self.out_proj = nn.Linear(self.num_v_heads * self.v_dim, hidden, bits=bits, bias=False)
        self.conv1d = MiniCPMV46DepthwiseConvTail(self.conv_dim, sequence_length)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        from .weights import CumulativeOperand, IdentityBatch, Scalar, Triangle

        self.chunk_scale = DerivedConstant(
            "model.gdn.chunk_scale", (1,), "float16", Scalar(1.0 / math.sqrt(self.k_dim))
        )
        self.minus_one = DerivedConstant("model.gdn.minus_one", (1,), "float16", Scalar(-1.0))
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)
        if sequence_length == 1:
            self.recurrent_scan = GDRRecurrentScan()
            self.chunk_inverse = None
            self.chunk_scan = None
        else:
            self.recurrent_scan = None
            self.cumsum = SSFPLinear(64, 64, bits=bits)
            self.cumsum_mantissa = DerivedConstant(
                "model.gdn.cumsum.mantissa", (1, 64, 64), "int8", CumulativeOperand(bits, "mantissa")
            )
            self.cumsum_scale = DerivedConstant(
                "model.gdn.cumsum.scale", (1, 1, 64), "float16", CumulativeOperand(bits, "scale")
            )
            self.mask_incl = DerivedConstant("model.gdn.mask_incl", (64, 64), "float16", Triangle(0))
            self.mask_strict = DerivedConstant("model.gdn.mask_strict", (64, 64), "float16", Triangle(-1))
            eye_count = self.num_v_heads * (sequence_length // 64) * 8
            self.eye8 = DerivedConstant(
                f"model.gdn.eye8.{eye_count}", (eye_count, 8, 8), "float16", IdentityBatch(eye_count)
            )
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
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        b, a = self._gate_projections(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = silu(self.conv1d.forward(cache_input))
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
        mask = reshape(linear_mask, (1, s, 1))
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(self.norm_l2(query), mask_qkv)
        query = mul(query, self.chunk_scale.value())
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(sigmoid(b), mask)
        gate = mul(
            mul(
                exp(reshape(constant(self.A_log.value()), (1, 1, nv))),
                softplus(add(a, constant(self.dt_bias.value()))),
            ),
            self.minus_one.value(),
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
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), silu(z))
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
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        b, a = self._gate_projections(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = self.conv1d.forward(cache_input)
        conv = silu(conv)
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
        mask = reshape(linear_mask, (1, s, 1))
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query = mul(self.norm_l2(query), mask_qkv)
        query = mul(query, self.chunk_scale.value())
        key = mul(self.norm_l2(key), mask_qkv)
        beta = mul(sigmoid(b), mask)
        gate = mul(
            mul(
                exp(reshape(constant(self.A_log.value()), (1, 1, nv))),
                softplus(add(a, constant(self.dt_bias.value()))),
            ),
            self.minus_one.value(),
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
                self.cumsum_mantissa.value(),
                self.cumsum_scale.value(),
            ),
        )
        mask_incl = self.mask_incl.value()
        mask_strict = self.mask_strict.value()
        gi = reshape(g, (1, nv, nchunks, 64, 1))
        gj = reshape(g, (1, nv, nchunks, 1, 64))
        decay = mul(exp(mul(sub(gi, gj), mask_incl)), mask_incl)
        beta = reshape(beta, (1, nv, nchunks, 64, 1))
        v_beta = mul(value, beta)
        k_beta = mul(key, beta)
        attn = mul(matmul(k_beta, transpose(key, (0, 1, 2, 4, 3))), decay)
        attn = mul(attn, mask_strict)
        attn = mul(attn, self.minus_one.value())
        eye = self.eye8.value()
        attn = self.chunk_inverse(attn, eye)
        v_new = matmul(attn, v_beta)
        k_cum = matmul(attn, mul(k_beta, reshape(exp(g), (1, nv, nchunks, 64, 1))))
        core = self.chunk_scan(query, key, v_new, k_cum, decay, mask_incl, g, ports.state)
        core = transpose(reshape(core, (1, nv, s, dv)), (0, 2, 1, 3))
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), silu(z))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out


class MiniCPMV46MLP(nn.Module):
    def __init__(self, config: MiniCPMV46CraftConfig, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj.forward(mul(silu(self.gate_proj.forward(hidden)), self.up_proj.forward(hidden)))


class MiniCPMV46FullLayer(nn.Model):
    def __init__(
        self,
        config: MiniCPMV46CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        ffn_bits: int,
        qkvp_bits: int,
    ) -> None:
        self.input_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MiniCPMV46Attention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=bits,
            qkvp_bits=qkvp_bits,
        )
        self.post_attention_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MiniCPMV46MLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        attended = add(
            hidden,
            self.self_attn.forward(self.input_layernorm.forward(hidden), ports, valid, current, cos, sin),
        )
        return add(attended, self.mlp.forward(self.post_attention_layernorm.forward(attended)))


class MiniCPMV46LinearLayer(nn.Model):
    def __init__(self, config: MiniCPMV46CraftConfig, *, sequence_length: int, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = MiniCPMV46LinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.post_attention_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MiniCPMV46MLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor]:
        attended, conv = self.linear_attn.forward(self.input_layernorm.forward(hidden), ports, linear_mask, current)
        attended = add(hidden, attended)
        return add(attended, self.mlp.forward(self.post_attention_layernorm.forward(attended))), conv


class MiniCPMV46LinearDecodeLayer(nn.Model):
    def __init__(self, config: MiniCPMV46CraftConfig, *, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = MiniCPMV46LinearAttention(config, sequence_length=1, bits=bits)
        self.post_attention_layernorm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MiniCPMV46MLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        linear_mask: Tensor,
        current: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        attended, conv, state = self.linear_attn.forward(
            self.input_layernorm.forward(hidden), ports, linear_mask, current
        )
        attended = add(hidden, attended)
        return (
            add(attended, self.mlp.forward(self.post_attention_layernorm.forward(attended))),
            conv,
            state,
        )


class MiniCPMV46Head(nn.Model):
    def __init__(self, config: MiniCPMV46CraftConfig, *, bits: int) -> None:
        self.norm = MiniCPMV46RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(
                    "model.language_model.norm.weight", transforms=(TensorTransform.add(1),), absolute=True
                ),
                "lm_head.weight": CheckpointBinding(
                    "model.language_model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
                    absolute=True,
                ),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        hidden = gather(hidden, sub(current, 1), dim=1)
        return self.lm_head.forward(self.norm.forward(hidden))
