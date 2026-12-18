"""tiiny_craft Qwen3.5 text decoder (prefill first)."""

from __future__ import annotations

import json
import math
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
    sub,
    transpose,
)
from tiiny_craft.ops.activation import lut_activation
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


REQUIRED_MTP_WEIGHT_KEYS: tuple[str, ...] = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.fc.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
    "mtp.norm.weight",
)


def checkpoint_tensor_keys(model_dir: str | Path) -> set[str]:
    """Read tensor keys from safetensors index or header without loading payloads."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        return set(json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", ()))
    single_path = root / "model.safetensors"
    if single_path.is_file():
        with single_path.open("rb") as stream:
            header_len = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_len).decode("utf-8"))
        return {key for key in header if key != "__metadata__"}
    return set()


@dataclass(frozen=True)
class Qwen35CraftConfig:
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
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    full_attention_interval: int
    mtp_num_hidden_layers: int = 0
    mtp_use_dedicated_embeddings: bool = False

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Qwen35CraftConfig":
        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        text = getattr(hf, "text_config", hf)
        if getattr(hf, "model_type", None) != "qwen3_5" or getattr(text, "model_type", None) not in (
            "qwen3_5_text",
            "qwen3_5_moe_text",
        ):
            raise ValueError(f"{model_dir}: expected a dense qwen3_5 text checkpoint")
        rope = getattr(text, "rope_parameters", None)
        if not isinstance(rope, dict):
            rope = dict(getattr(text, "rope_scaling", None) or {})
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
            mrope_section=tuple(int(v) for v in rope.get("mrope_section", (11, 11, 10))),
            tie_word_embeddings=bool(getattr(text, "tie_word_embeddings", False)),
            hidden_act=str(getattr(text, "hidden_act", "silu")),
            layer_types=tuple(getattr(text, "layer_types", ())),
            linear_num_key_heads=int(text.linear_num_key_heads),
            linear_num_value_heads=int(text.linear_num_value_heads),
            linear_key_head_dim=int(text.linear_key_head_dim),
            linear_value_head_dim=int(text.linear_value_head_dim),
            linear_conv_kernel_dim=int(text.linear_conv_kernel_dim),
            full_attention_interval=int(getattr(text, "full_attention_interval", 4)),
            mtp_num_hidden_layers=int(getattr(text, "mtp_num_hidden_layers", 0) or 0),
            mtp_use_dedicated_embeddings=bool(getattr(text, "mtp_use_dedicated_embeddings", False)),
        )

    def validate(
        self,
        *,
        context_length: int,
        sequence_lengths: tuple[int, ...],
        mtp_num_draft_tokens: int = 0,
        mtp_sequence_lengths: tuple[int, ...] = (),
        model_dir: str | Path | None = None,
    ) -> None:
        problems: list[str] = []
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
        if self.rotary_dim != 64 or self.mrope_section != (11, 11, 10):
            problems.append("only rotary_dim=64 and mrope_section=(11,11,10) are described")
        if self.head_dim % 2 or self.rotary_dim % 2 or self.hidden_size % 64:
            problems.append("head/rotary/hidden alignment is invalid")
        if (self.linear_num_value_heads * self.linear_value_head_dim) % 64:
            problems.append("linear value width must be a multiple of 64")
        if self.linear_conv_kernel_dim != 4:
            problems.append("only conv kernel 4 is described")
        if not sequence_lengths:
            problems.append("at least one sequence length is required")
        allowed_lengths: set[int] = {1, 256}
        if mtp_num_draft_tokens < 0:
            problems.append("mtp_num_draft_tokens must be nonnegative")
        elif mtp_num_draft_tokens > 0:
            verify_len = mtp_num_draft_tokens + 1
            if verify_len >= 64:
                problems.append("MTP verify length must be < 64")
            allowed_lengths.add(verify_len)
            if self.mtp_num_hidden_layers < 1:
                problems.append("checkpoint config has mtp_num_hidden_layers < 1")
            if self.mtp_use_dedicated_embeddings:
                problems.append("dedicated MTP embeddings are not supported")
            if not mtp_sequence_lengths:
                problems.append("mtp_sequence_lengths is required when MTP is enabled")
            for mtp_len in mtp_sequence_lengths:
                if mtp_len < 1 or mtp_len > context_length:
                    problems.append(f"invalid MTP sequence length {mtp_len}")
            if model_dir is not None:
                keys = checkpoint_tensor_keys(model_dir)
                missing = [key for key in REQUIRED_MTP_WEIGHT_KEYS if key not in keys]
                if missing:
                    problems.append(
                        f"checkpoint is missing {len(missing)} required MTP weight(s), e.g. {missing[:3]}"
                    )
        for length in sequence_lengths:
            if length not in allowed_lengths:
                problems.append(f"this craft graph supports sequence lengths {sorted(allowed_lengths)}")
            if length >= 64 and length % 64:
                problems.append("prefill sequence length must be a multiple of 64")
            if length > context_length:
                problems.append("sequence length exceeds context")
        if context_length < 256 or context_length % 64:
            problems.append("context_length must be a multiple of 64")
        if problems:
            raise ValueError("unsupported Qwen3.5 craft export: " + "; ".join(problems))


class Qwen35RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class Qwen35Rope(nn.Model):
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
        mt = tir.constant("model.rotary.mask_t", tir.TensorSpec((half,)))
        mh = tir.constant("model.rotary.mask_h", tir.TensorSpec((half,)))
        mw = tir.constant("model.rotary.mask_w", tir.TensorSpec((half,)))
        mt = reshape(mt, (1, 1, half))
        mh = reshape(mh, (1, 1, half))
        mw = reshape(mw, (1, 1, half))
        ct = reshape(gather(cos_table, time_ids, dim=0), (1, 1, self.sequence_length, half))
        ch = reshape(gather(cos_table, height_ids, dim=0), (1, 1, self.sequence_length, half))
        cw = reshape(gather(cos_table, width_ids, dim=0), (1, 1, self.sequence_length, half))
        st = reshape(gather(sin_table, time_ids, dim=0), (1, 1, self.sequence_length, half))
        sh = reshape(gather(sin_table, height_ids, dim=0), (1, 1, self.sequence_length, half))
        sw = reshape(gather(sin_table, width_ids, dim=0), (1, 1, self.sequence_length, half))
        cos = add(add(mul(ct, mt), mul(ch, mh)), mul(cw, mw))
        sin = add(add(mul(st, mt), mul(sh, mh)), mul(sw, mw))
        return cos, sin


class Qwen35Attention(nn.Module):
    def __init__(
        self,
        config: Qwen35CraftConfig,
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
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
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


class Qwen35DepthwiseConvTail(nn.Module):
    """Match the ONNX wrapper's four-tap Slice/Mul/Add convolution tail."""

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


class Qwen35LinearAttention(nn.Module):
    """GatedDeltaNet prefill; state is updated in place by the native chunk scan."""

    def __init__(
        self,
        config: Qwen35CraftConfig,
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
        self.conv1d = Qwen35DepthwiseConvTail(self.conv_dim, sequence_length)
        self.conv_cache_slice = DynamicSlice(valid_length=4, axes=2)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))
        self.chunk_scale = 1.0 / math.sqrt(self.k_dim)
        self.norm_l2 = Normalization(p=2, dim=-1, eps=5e-5)
        if sequence_length < 64:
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
        mask = reshape(linear_mask, (1, s, 1))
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
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), _activation(z, "silu"))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        return output, cache_out, new_state

    def _verify_forward(
        self,
        hidden: Tensor,
        ports: GDNCachePorts[Tensor],
        linear_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Single-pass WY Gated DeltaNet for MTP verify, emitting compact rollback buffers."""
        s = self.sequence_length
        nv, dk, dv = self.num_v_heads, self.k_dim, self.v_dim
        qkv = self.in_proj_qkv.forward(hidden)
        z = reshape(self.in_proj_z.forward(hidden), (1, s, nv, dv))
        b, a = self._gate_projections(hidden)
        mixed = transpose(qkv, (0, 2, 1))
        cache_input = concat((ports.conv, mixed), 2)
        conv = _activation(self.conv1d.forward(cache_input), "silu")
        conv = mul(conv, reshape(linear_mask, (1, 1, s)))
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

        g_steps = [Slice(2, 0, 1)(gate)]
        for step in range(1, s):
            g_steps.append(add(g_steps[-1], Slice(2, step, step + 1)(gate)))
        g_cum = concat(tuple(g_steps), 2)

        mask_incl = tir.constant("model.gdn.wy_mask_incl", tir.TensorSpec((1, 1, s, s)))
        mask_strict = tir.constant("model.gdn.wy_mask_strict", tir.TensorSpec((1, 1, s, s)))
        eye_s = tir.constant("model.gdn.wy_eye", tir.TensorSpec((1, 1, s, s)))

        gi = reshape(g_cum, (1, nv, s, 1))
        gj = reshape(g_cum, (1, nv, 1, s))
        d_incl = mul(_activation(mul(sub(gi, gj), mask_incl), "exp"), mask_incl)
        d_strict = mul(d_incl, mask_strict)
        alpha = reshape(_activation(g_cum, "exp"), (1, nv, s, 1))

        # Read recurrent state S_0 once via [Q; K] @ S_0 instead of s sequential recurrent scans.
        qk = concat((query, key), 2)
        qks = matmul(qk, ports.state)
        qs = Slice(2, 0, s)(qks)
        ks = Slice(2, s, 2 * s)(qks)

        qk_k = matmul(qk, transpose(key, (0, 1, 3, 2)))
        qk_mat = Slice(2, 0, s)(qk_k)
        kk = Slice(2, s, 2 * s)(qk_k)

        # Exact Neumann inverse of (I + B) for strictly lower-triangular s x s matrix B (B^s == 0).
        beta_col = reshape(beta, (1, nv, s, 1))
        b_mat = mul(beta_col, mul(kk, d_strict))
        inv = sub(eye_s, b_mat)
        power = b_mat
        order = 2
        while order < s:
            power = matmul(power, power)
            inv = matmul(inv, add(eye_s, power))
            order *= 2

        w_mat = matmul(inv, mul(beta_col, sub(value, mul(alpha, ks))))
        core = add(mul(alpha, qs), matmul(mul(qk_mat, d_incl), w_mat))

        core = transpose(core, (0, 2, 1, 3))
        z = reshape(z, (1, s, nv, dv))
        core = mul(self.norm.forward(core), _activation(z, "silu"))
        core = reshape(core, (1, s, nv * dv))
        output = mul(self.out_proj.forward(core), mask)
        kw_buf = concat((key, w_mat), 2)
        da_buf = concat((d_incl, alpha), 3)
        return output, cache_input, kw_buf, da_buf

    def forward(
        self,
        hidden: Tensor,
        ports: GDNCachePorts[Tensor],
        linear_mask: Tensor,
        current: Tensor,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.sequence_length == 1:
            return self._decode_forward(hidden, ports, linear_mask, current)
        if self.sequence_length < 64:
            return self._verify_forward(hidden, ports, linear_mask)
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


class Qwen35MLP(nn.Module):
    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.gate_proj = nn.SSFPLinear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.SSFPLinear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.SSFPLinear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj.forward(
            mul(_activation(self.gate_proj.forward(hidden), "silu"), self.up_proj.forward(hidden))
        )


class Qwen35FullLayer(nn.Model):
    def __init__(
        self,
        config: Qwen35CraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        bits: int,
        ffn_bits: int,
        qkvp_bits: int,
    ) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen35Attention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=bits,
            qkvp_bits=qkvp_bits,
        )
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen35MLP(config, bits=ffn_bits)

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


class Qwen35LinearLayer(nn.Model):
    def __init__(self, config: Qwen35CraftConfig, *, sequence_length: int, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = Qwen35LinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen35MLP(config, bits=ffn_bits)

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


class Qwen35LinearDecodeLayer(nn.Model):
    def __init__(self, config: Qwen35CraftConfig, *, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = Qwen35LinearAttention(config, sequence_length=1, bits=bits)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen35MLP(config, bits=ffn_bits)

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


class Qwen35LinearVerifyLayer(nn.Model):
    def __init__(self, config: Qwen35CraftConfig, *, sequence_length: int, bits: int, ffn_bits: int) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = Qwen35LinearAttention(config, sequence_length=sequence_length, bits=bits)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen35MLP(config, bits=ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        linear_mask: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        attended, conv_buf, kw_buf, da_buf = self.linear_attn._verify_forward(
            self.input_layernorm.forward(hidden), ports, linear_mask
        )
        attended = add(hidden, attended)
        out = add(attended, self.mlp.forward(self.post_attention_layernorm.forward(attended)))
        return out, conv_buf, kw_buf, da_buf


class Qwen35GDNUnpack(nn.Model):
    """Unpack a stacked per-layer rollback tensor along axis 0 into individual layer slices."""

    def __init__(self, count: int) -> None:
        self.count = count

    def forward(self, packed: Tensor) -> tuple[Tensor, ...]:
        return tuple(Slice(0, index, index + 1)(packed) for index in range(self.count))


def make_gdn_pack_block(count: int):
    """Build a fixed-arity parameterless Craft block that stacks `count` layer tensors along axis 0."""
    args = ", ".join(f"x{index}" for index in range(count))
    namespace: dict[str, object] = {"concat": concat, "Tensor": Tensor}
    source = f"def gdn_pack({args}):\n    return concat(({args},), 0)\n"
    exec(compile(source, "<qwen35_gdn_pack>", "exec"), namespace)
    fn = namespace["gdn_pack"]
    fn.__annotations__ = {**{f"x{index}": Tensor for index in range(count)}, "return": Tensor}
    fn.__qualname__ = "Qwen35GDNPack.forward"
    return tir.block(fn)


class Qwen35GDNCommitLayer(nn.Model):
    """Zero-weight per-layer GDN state/conv commit from verify's compact WY rollback buffers."""

    def __init__(self, config: Qwen35CraftConfig, *, sequence_length: int) -> None:
        self.nv = config.linear_num_value_heads
        self.s = sequence_length
        self.kernel_size = config.linear_conv_kernel_dim

    def forward(
        self,
        step_onehot: Tensor,
        conv_buf: Tensor,
        kw_buf: Tensor,
        da_buf: Tensor,
        ports: GDNCachePorts[Tensor],
    ) -> tuple[Tensor, Tensor]:
        s = self.s
        k_buf = Slice(2, 0, s)(kw_buf)
        w_buf = Slice(2, s, 2 * s)(kw_buf)
        d_buf = Slice(3, 0, s)(da_buf)
        a_buf = Slice(3, s, s + 1)(da_buf)

        alpha_acc = reduce_sum(mul(a_buf, step_onehot), dim=2, keepdim=True)
        d_row = reshape(reduce_sum(mul(d_buf, step_onehot), dim=2, keepdim=True), (1, self.nv, s, 1))
        k_tilde = mul(k_buf, d_row)
        delta = matmul(transpose(k_tilde, (0, 1, 3, 2)), w_buf)
        new_state = add(mul(ports.state, alpha_acc), delta)

        conv_sel = reshape(step_onehot, (1, 1, s))
        conv_acc = mul(Slice(2, 1, 1 + self.kernel_size)(conv_buf), Slice(2, 0, 1)(conv_sel))
        for step in range(1, s):
            conv_acc = add(
                conv_acc,
                mul(Slice(2, step + 1, step + 1 + self.kernel_size)(conv_buf), Slice(2, step, step + 1)(conv_sel)),
            )
        return conv_acc, new_state


class Qwen35Head(nn.Model):
    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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


class Qwen35MTPPrefillHead(nn.Model):
    """Target prefill head exposing last-token logits and full-chunk post-norm hidden states."""

    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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

    def forward(self, hidden: Tensor, current: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm.forward(hidden)
        last = gather(normed, sub(current, 1), dim=1)
        return self.lm_head.forward(last), normed


class Qwen35MTPFullHead(nn.Model):
    """Target verify/decode head returning all-position logits and post-norm hidden states."""

    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.norm.forward(hidden)
        return self.lm_head.forward(normed), normed


class Qwen35MTPFusion(nn.Model):
    """Fuse next-token embeddings and post-norm hidden states in [embedding, hidden] order."""

    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.pre_fc_norm_embedding = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc = nn.SSFPLinear(2 * config.hidden_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, next_token_embedding: Tensor, target_hidden: Tensor) -> Tensor:
        emb = self.pre_fc_norm_embedding.forward(next_token_embedding)
        hid = self.pre_fc_norm_hidden.forward(target_hidden)
        return self.fc.forward(concat((emb, hid), 2))


class Qwen35MTPDecodeHead(nn.Model):
    """MTP draft head returning shared lm_head logits and post-mtp.norm hidden states."""

    def __init__(self, config: Qwen35CraftConfig, *, bits: int) -> None:
        self.mtp_norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "mtp_norm.weight": CheckpointBinding(
                    "mtp.norm.weight", transforms=(TensorTransform.add(1),), absolute=True
                ),
                "lm_head.weight": CheckpointBinding(
                    "model.language_model.embed_tokens.weight" if config.tie_word_embeddings else "lm_head.weight",
                    absolute=True,
                ),
            }
        )

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.mtp_norm.forward(hidden)
        return self.lm_head.forward(normed), normed


class Qwen35MTPNormHead(nn.Model):
    """MTP prefill/catchup head populating KV cache without running lm_head."""

    def __init__(self, config: Qwen35CraftConfig) -> None:
        self.mtp_norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.set_checkpoint_bindings(
            {
                "mtp_norm.weight": CheckpointBinding(
                    "mtp.norm.weight", transforms=(TensorTransform.add(1),), absolute=True
                ),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        normed = self.mtp_norm.forward(hidden)
        return gather(normed, sub(current, 1), dim=1)
