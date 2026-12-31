"""Fish Audio Drama 3 language backbone adapted from the local Qwen3.5 MoE Craft decoder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    FlashAttention,
    GDRBlockTriInverse,
    GDRChunkScan,
    GDRRecurrentScan,
    RMSNorm,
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
    transpose,
)
from tiiny_craft.ops.activation import lut_activation
from tiiny_craft.ops.reduction import reduce_sum
from tiiny_craft.ops.tensor import slice_tensor
from tiiny_craft.weights.ssfp import SSFPLinearWeights

from .specs import CodebookMTPConfig
from .weights import expert_bindings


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
class Drama3Config:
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
    hidden_act: str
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
    norm_topk_prob: bool = True
    attention_bias: bool = False
    attn_output_gate: bool = True
    rope_type: str = "default"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Drama3Config":
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        raw = config.get("text_config") or {}
        decoder = config.get("audio_decoder_config") or {}
        if (
            config.get("model_type") != "fish_omni"
            or raw.get("model_type") != "fish_omni_text"
            or decoder.get("decoder_type") != "codebook_mtp_shared"
        ):
            raise ValueError(f"{model_dir}: expected a Drama 3 fish_omni checkpoint with a Codebook-MTP decoder")
        quant = config.get("quantization_config") or {}
        if quant.get("quant_method") != "bsgemm-moe" or quant.get("weight_block_size") != [128, 128]:
            raise ValueError("Drama 3 requires 128x128 block-FP8 bsgemm-moe experts")
        for name in ("layernorm_zero_centered_gamma", "use_qk_norm", "shared_expert_gate"):
            if not raw.get(name, True):
                raise ValueError(f"Drama 3 requires {name}=true")
        if raw.get("rotary_interleaved", False):
            raise ValueError("Drama 3 backbone requires non-interleaved RoPE")
        if raw.get("tie_word_embeddings", False):
            raise ValueError("Drama 3 requires a separate lm_head")
        if "mlp_layer_types" in raw and raw["mlp_layer_types"] != ["moe"] * raw["num_hidden_layers"]:
            raise ValueError("Drama 3 requires MoE in every backbone layer")
        text = SimpleNamespace(**raw)
        rope = raw.get("rope_parameters") or raw
        rotary_dim = int(
            text.head_dim * float(rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25)))
        )
        return cls(
            hidden_size=int(text.hidden_size),
            intermediate_size=int(text.shared_expert_intermediate_size),
            num_hidden_layers=int(text.num_hidden_layers),
            num_attention_heads=int(text.num_attention_heads),
            num_key_value_heads=int(text.num_key_value_heads),
            head_dim=int(text.head_dim),
            rms_norm_eps=float(text.rms_norm_eps),
            vocab_size=int(text.vocab_size),
            max_position_embeddings=int(text.max_position_embeddings),
            rope_theta=float(rope.get("rope_theta", 10000000.0)),
            rotary_dim=rotary_dim,
            hidden_act=str(getattr(text, "hidden_act", "silu")),
            layer_types=tuple(getattr(text, "layer_types", ())),
            linear_num_key_heads=int(text.linear_num_key_heads),
            linear_num_value_heads=int(text.linear_num_value_heads),
            linear_key_head_dim=int(text.linear_key_head_dim),
            linear_value_head_dim=int(text.linear_value_head_dim),
            linear_conv_kernel_dim=int(text.linear_conv_kernel_dim),
            full_attention_interval=int(getattr(text, "full_attention_interval", 4)),
            moe_intermediate_size=int(text.moe_intermediate_size),
            num_experts=int(text.num_experts),
            num_experts_per_tok=int(text.num_experts_per_tok),
            norm_topk_prob=raw.get("norm_topk_prob", True),
            attention_bias=bool(getattr(text, "attention_bias", False)),
            attn_output_gate=bool(getattr(text, "attn_output_gate", True)),
            rope_type=str(rope.get("rope_type", rope.get("type", "default"))),
        )

    def validate(self, *, context_length: int, sequence_lengths: tuple[int, ...]) -> None:
        problems: list[str] = []
        if self.attention_bias or not self.attn_output_gate:
            problems.append("full attention requires no projection bias and attn_output_gate=True")
        if self.rope_type != "default":
            problems.append(f"rope_type={self.rope_type!r} requires a different frequency table")
        if (
            self.num_attention_heads < 1
            or self.num_key_value_heads < 1
            or self.num_attention_heads % self.num_key_value_heads
        ):
            problems.append("num_attention_heads must be a multiple of positive num_key_value_heads")
        if self.linear_num_key_heads < 1 or self.linear_num_value_heads % self.linear_num_key_heads:
            problems.append("linear value heads must be a multiple of positive key heads")
        if self.linear_num_value_heads < 16 or self.linear_num_value_heads % 16:
            problems.append("linear value heads must be a positive multiple of 16 for gate projection packing")
        if self.num_experts < 32 or self.num_experts % 32:
            problems.append("num_experts must be a positive multiple of 32")
        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            problems.append("num_experts_per_tok must be in [1, num_experts]")
        if any(width < 128 or width % 128 for width in (self.moe_intermediate_size, self.hidden_size)):
            problems.append("routed expert input and output widths must be divisible by the FP8 block size (128)")
        if self.intermediate_size < 64 or self.intermediate_size % 64:
            problems.append("shared_expert_intermediate_size must be a positive multiple of 64")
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
        if self.rotary_dim != 64 or self.head_dim <= self.rotary_dim or self.head_dim % 64:
            problems.append("expected a 64-wide partial RoPE and a larger 64-aligned head")
        if context_length > self.max_position_embeddings:
            problems.append("context exceeds max_position_embeddings")
        if (self.linear_num_value_heads * self.linear_value_head_dim) % 64:
            problems.append("linear value width must be a multiple of 64")
        if self.linear_conv_kernel_dim != 4:
            problems.append("only conv kernel 4 is described")
        if not sequence_lengths:
            problems.append("at least one sequence length is required")
        for length in sequence_lengths:
            if length not in (1, 256):
                problems.append("this craft graph supports sequence lengths 1 and 256")
            if length > context_length:
                problems.append("sequence length exceeds context")
        if context_length < 256 or context_length % 64:
            problems.append("context_length must be a multiple of 64")
        if problems:
            raise ValueError("unsupported Drama 3 backbone: " + "; ".join(problems))


class Drama3RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class Drama3Rope(nn.Model):
    def __init__(self, *, context_length: int, rotary_dim: int, sequence_length: int) -> None:
        self.context_length = context_length
        self.rotary_dim = rotary_dim
        self.sequence_length = sequence_length

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        spec = tir.TensorSpec((self.context_length, self.rotary_dim))
        shape = (1, 1, self.sequence_length, self.rotary_dim)
        cos = gather(tir.constant("model.rotary.cos", spec), position_ids, dim=0)
        sin = gather(tir.constant("model.rotary.sin", spec), position_ids, dim=0)
        return reshape(cos, shape), reshape(sin, shape)


class Drama3Attention(nn.Module):
    def __init__(
        self,
        config: Drama3Config | CodebookMTPConfig,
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
        self.q_norm = Drama3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Drama3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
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
        query = reshape(slice_tensor(qg, 3, 0, hd), (1, s, h, hd))
        gate = reshape(slice_tensor(qg, 3, hd, 2 * hd), (1, s, h, hd))
        query = self.q_norm.forward(query)
        key = self.k_norm.forward(reshape(self.k_proj(hidden), (1, s, self.num_kv_heads, hd)))
        value = reshape(self.v_proj(hidden), (1, s, self.num_kv_heads, hd))
        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        value = transpose(value, (0, 2, 1, 3))
        q_rot = self.rope(slice_tensor(query, 3, 0, rd), cos, sin)
        q_pass = slice_tensor(query, 3, rd, hd)
        query = concat((q_rot, q_pass), 3)
        k_rot = self.rope(slice_tensor(key, 3, 0, rd), cos, sin)
        k_pass = slice_tensor(key, 3, rd, hd)
        key = concat((k_rot, k_pass), 3)
        key = self.cache(key, ports.key, valid_length=valid, current_length=current)
        value = self.cache(value, ports.value, valid_length=valid, current_length=current)
        context = self.attention(query, key, value, past_seq_length=valid, current_input_length=current)
        context = transpose(context, (0, 2, 1, 3))
        context = mul(context, _activation(gate, "sigmoid"))
        return self.o_proj.forward(reshape(context, (1, s, h * hd)))


class Drama3DepthwiseConvTail(nn.Module):
    """Causal four-tap depthwise convolution on the cached prefix and current input."""

    def __init__(self, channels: int, sequence_length: int) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = self.weight.value()
        output = mul(
            slice_tensor(hidden, 2, 1, 1 + self.sequence_length),
            reshape(slice_tensor(weight, 2, 0, 1), (1, self.channels, 1)),
        )
        for index in range(1, 4):
            output = add(
                output,
                mul(
                    slice_tensor(hidden, 2, 1 + index, 1 + index + self.sequence_length),
                    reshape(slice_tensor(weight, 2, index, index + 1), (1, self.channels, 1)),
                ),
            )
        return output


class Drama3LinearAttention(nn.Module):
    """GatedDeltaNet prefill; state is updated in place by the native chunk scan."""

    def __init__(
        self,
        config: Drama3Config,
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
        self.conv1d = Drama3DepthwiseConvTail(self.conv_dim, sequence_length)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        # Fish adds epsilon to the squared norm. RMSNorm divides the sum by dk first.
        self.norm_l2 = RMSNorm(self.k_dim, eps=1e-6 / self.k_dim)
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

    def _normalize_qk(self, query: Tensor, key: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        spec = tir.TensorSpec((self.k_dim,))
        query = self.norm_l2(query, tir.constant("model.gdn.query_gain", spec))
        key = self.norm_l2(key, tir.constant("model.gdn.key_gain", spec))
        return mul(query, mask), mul(key, mask)

    def _gate_projections(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        if self.num_v_heads % 32:
            projected = self.in_proj_ba(hidden)
            return (
                slice_tensor(projected, 2, 0, self.num_v_heads),
                slice_tensor(projected, 2, self.num_v_heads, 2 * self.num_v_heads),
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
        conv = _activation(self.conv1d.forward(cache_input), "silu")
        conv = mul(conv, reshape(linear_mask, (1, 1, s)))
        cache_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = self.num_k_heads * dk
        query = reshape(slice_tensor(mixed, 2, 0, key_width), (1, s, self.num_k_heads, dk))
        key = reshape(slice_tensor(mixed, 2, key_width, 2 * key_width), (1, s, self.num_k_heads, dk))
        value = reshape(slice_tensor(mixed, 2, 2 * key_width, self.conv_dim), (1, s, nv, dv))
        if nv != self.num_k_heads:
            query = repeat_interleave(query, nv // self.num_k_heads, dim=2)
            key = repeat_interleave(key, nv // self.num_k_heads, dim=2)
        mask = reshape(linear_mask, (1, s, 1))
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query, key = self._normalize_qk(query, key, mask_qkv)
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
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), _activation(z, "silu"))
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
        conv = _activation(conv, "silu")
        conv = mul(conv, reshape(linear_mask, (1, 1, s)))
        cache_out = self.conv_cache_slice(cache_input, current)
        mixed = transpose(conv, (0, 2, 1))
        key_width = self.num_k_heads * dk
        query = reshape(slice_tensor(mixed, 2, 0, key_width), (1, s, self.num_k_heads, dk))
        key = reshape(slice_tensor(mixed, 2, key_width, 2 * key_width), (1, s, self.num_k_heads, dk))
        value = reshape(slice_tensor(mixed, 2, 2 * key_width, self.conv_dim), (1, s, nv, dv))
        if nv != self.num_k_heads:
            query = repeat_interleave(query, nv // self.num_k_heads, dim=2)
            key = repeat_interleave(key, nv // self.num_k_heads, dim=2)
        mask = reshape(linear_mask, (1, s, 1))
        mask_qkv = reshape(linear_mask, (1, s, 1, 1))
        value = mul(value, mask_qkv)
        query, key = self._normalize_qk(query, key, mask_qkv)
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
        eye = tir.constant(
            "model.gdn.eye8",
            tir.TensorSpec((1 * nv * nchunks * 8, 8, 8)),
        )
        attn = self.chunk_inverse(attn, eye)
        v_new = matmul(attn, v_beta)
        k_cum = matmul(attn, mul(k_beta, reshape(_activation(g, "exp"), (1, nv, nchunks, 64, 1))))
        core = self.chunk_scan(query, key, v_new, k_cum, decay, mask_incl, g, ports.state)
        core = transpose(reshape(core, (1, nv, s, dv)), (0, 2, 1, 3))
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), _activation(z, "silu"))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out


class Drama3SharedExpert(nn.Module):
    def __init__(self, config: Drama3Config, *, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Drama3SharedGate(nn.Module):
    """One sigmoid gate per token for the shared expert."""

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.weight = nn.Parameter((1, hidden_size))

    def forward(self, hidden: Tensor) -> Tensor:
        weight = reshape(self.weight.value(), (1, 1, self.hidden_size))
        return sigmoid(reduce_sum(mul(hidden, weight), dim=-1, keepdim=True))


class Drama3SparseMLP(nn.Module):
    def __init__(self, config: Drama3Config, *, bits: int, shared_bits: int) -> None:
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bits=bits, bias=False)
        self.experts = nn.MoE(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            bits=bits,
            normalize_routing_weights=config.norm_topk_prob,
        )
        self.experts.set_checkpoint_bindings(expert_bindings(config.num_experts))
        self.shared_expert = Drama3SharedExpert(config, bits=shared_bits)
        self.shared_expert_gate = Drama3SharedGate(config.hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        # XH2's fused MoE gate exponentiates the selected logits in FP16.
        # A fixed shift gives large logits more headroom without clipping the softmax tail.
        logits = self.gate(hidden)
        logits = sub(logits, 4.0)
        sparse = self.experts(hidden, softmax(logits, dim=-1))
        shared = mul(self.shared_expert(hidden), self.shared_expert_gate(hidden))
        return add(sparse, shared)


class Drama3FullLayer(nn.Model):
    def __init__(
        self,
        config: Drama3Config,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        ffn_bits: int,
        moe_bits: int,
        qkvp_bits: int,
    ) -> None:
        self.input_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Drama3Attention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=bits,
            qkvp_bits=qkvp_bits,
        )
        self.post_attention_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Drama3SparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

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


class Drama3LinearLayer(nn.Model):
    def __init__(self, config: Drama3Config, *, sequence_length: int, bits: int, ffn_bits: int, moe_bits: int) -> None:
        self.input_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = Drama3LinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.post_attention_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Drama3SparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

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


class Drama3LinearDecodeLayer(nn.Model):
    def __init__(self, config: Drama3Config, *, bits: int, ffn_bits: int, moe_bits: int) -> None:
        self.input_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = Drama3LinearAttention(config, sequence_length=1, bits=bits)
        self.post_attention_layernorm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Drama3SparseMLP(config, bits=moe_bits, shared_bits=ffn_bits)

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


class Drama3Head(nn.Model):
    def __init__(self, config: Drama3Config, *, bits: int) -> None:
        self.norm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(
                    "model.language_model.norm.weight", transforms=(TensorTransform.add(1),), absolute=True
                ),
                "lm_head.weight": CheckpointBinding("lm_head.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> tuple[Tensor, Tensor]:
        # The audio decoder prefills every valid row. Only the last one needs vocabulary logits.
        normed = self.norm.forward(hidden)
        last = gather(normed, sub(current, 1), dim=1)
        return self.lm_head.forward(last), normed
