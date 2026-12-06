"""MOSS Image 1024-token Qwen3.5 hybrid text encoder with fused 2-block text projection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    GDRBlockTriInverse,
    GDRChunkScan,
    MaskedAdd,
    RMSNorm,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    concat,
    exp,
    group_matmul,
    matmul,
    mul,
    nn,
    repeat_interleave,
    reshape,
    sigmoid,
    silu,
    softmax,
    softplus,
    sub,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    partial_rotary_factor: float = 0.25
    layer_types: tuple[str, ...] = ()
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    @classmethod
    def from_dict(cls, config: dict) -> TextConfig:
        text = config.get("text_config", config)
        rope = text.get("rope_parameters") or {}
        values = {name: text[name] for name in cls.__dataclass_fields__ if name in text}
        if "layer_types" in values:
            values["layer_types"] = tuple(values["layer_types"])
        if "partial_rotary_factor" in rope:
            values["partial_rotary_factor"] = float(rope["partial_rotary_factor"])
        return cls(**values)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def conv_dim(self) -> int:
        return (
            2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
        )

    @property
    def linear_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "linear_attention")

    @property
    def full_indices(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == "full_attention")

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length must match num_hidden_layers")
        if any(kind not in ("linear_attention", "full_attention") for kind in self.layer_types):
            raise ValueError("unsupported MOSS text layer type")
        if self.linear_conv_kernel_dim != 4:
            raise ValueError("MOSS text encoder requires linear_conv_kernel_dim=4")


@dataclass(frozen=True)
class TextProjectionConfig:
    text_dim: int = 4096
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_blocks: int = 2
    rope_base: float = 10000.0

    @classmethod
    def from_dict(cls, config: dict) -> TextProjectionConfig:
        return cls(**{name: config[name] for name in cls.__dataclass_fields__ if name in config})

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads


@dataclass(frozen=True)
class ConstantArray:
    kind: str
    shape: tuple[int, ...]
    value: float = 0.0

    def build(self) -> np.ndarray:
        if self.kind == "zeros":
            return np.zeros(self.shape, dtype=np.float16)
        if self.kind == "full":
            return np.full(self.shape, self.value, dtype=np.float16)
        if self.kind == "cumsum_T":
            n = self.shape[0]
            return np.triu(np.ones((n, n), dtype=np.float16))
        if self.kind == "mask_incl":
            n = self.shape[0]
            return np.tril(np.ones((n, n), dtype=np.float16))
        if self.kind == "neg_mask_strict":
            n = self.shape[0]
            return -np.tril(np.ones((n, n), dtype=np.float16), k=-1)
        if self.kind == "eye":
            batches, k, _ = self.shape
            return np.ascontiguousarray(np.broadcast_to(np.eye(k, dtype=np.float16), (batches, k, k)).copy())
        raise ValueError(f"unknown constant kind: {self.kind!r}")


@dataclass(frozen=True)
class TextProjRopeTable:
    length: int
    head_dim: int
    base: float
    sine: bool

    def build(self) -> np.ndarray:
        num_bands = self.head_dim // 8
        exponent = torch.arange(num_bands, dtype=torch.float32) / num_bands
        bands = 1.0 / (self.base**exponent)
        coords = torch.zeros(self.length, 4, dtype=torch.float32)
        coords[:, 1] = torch.arange(self.length, dtype=torch.float32)
        phase = coords.unsqueeze(-1) * bands
        half = (phase.sin() if self.sine else phase.cos()).flatten(-2)
        full = torch.cat((half, half), dim=-1).reshape(1, self.length, 1, self.head_dim)
        return full.to(torch.float16).numpy()


def _situ(hidden: Tensor, gate: Tensor) -> Tensor:
    gate_act = mul(mul(tanh(mul(gate, 0.25)), 4.0), sigmoid(gate))
    hidden_act = mul(tanh(mul(hidden, 0.04)), 25.0)
    return mul(gate_act, hidden_act)


class Qwen35RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        super().__init__(hidden_size, eps=eps)
        self.weight = nn.Parameter(
            (hidden_size,), binding=CheckpointBinding("weight", transforms=(TensorTransform.add(1),))
        )


class MOSSDepthwiseConvTail(nn.Module):
    def __init__(self, channels: int, seq_len: int) -> None:
        self.channels = channels
        self.seq_len = seq_len
        self.weight = nn.Parameter((channels, 1, 4))

    def forward(self, history: Tensor) -> Tensor:
        w = self.weight.value()
        out = mul(
            Slice(2, 1, 1 + self.seq_len)(history),
            reshape(Slice(2, 0, 1)(w), (1, self.channels, 1)),
        )
        for k in range(1, 4):
            out = add(
                out,
                mul(
                    Slice(2, 1 + k, 1 + k + self.seq_len)(history),
                    reshape(Slice(2, k, k + 1)(w), (1, self.channels, 1)),
                ),
            )
        return out


class MOSSLinearAttention(nn.Module):
    def __init__(self, config: TextConfig, seq_len: int, bits: int) -> None:
        self.seq_len = seq_len
        self.num_chunks = seq_len // 64
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.k_dim
        self.value_dim = self.num_v_heads * self.v_dim
        self.conv_dim = config.conv_dim
        self.chunk_scale = 1.0 / math.sqrt(self.k_dim)
        self.qk_eps = 1e-6 / self.k_dim

        h = config.hidden_size
        self.in_proj_qkv = nn.Linear(h, self.conv_dim, bits=bits, bias=False)
        self.in_proj_z = nn.Linear(h, self.value_dim, bits=bits, bias=False)
        self.in_proj_b = nn.Linear(h, self.num_v_heads, bits=bits, bias=False)
        self.in_proj_a = nn.Linear(h, self.num_v_heads, bits=bits, bias=False)
        self.out_proj = nn.Linear(self.value_dim, h, bits=bits, bias=False)
        self.conv1d = MOSSDepthwiseConvTail(self.conv_dim, seq_len)
        self.norm = nn.RMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.A_log = nn.Parameter((self.num_v_heads,))
        self.dt_bias = nn.Parameter((self.num_v_heads,))

        self.zero_conv = DerivedConstant(
            "text.gdn.zero_conv", (1, self.conv_dim, 4), "float16", ConstantArray("zeros", (1, self.conv_dim, 4))
        )
        self.qk_weight = DerivedConstant(
            "text.gdn.qk_weight",
            (self.k_dim,),
            "float16",
            ConstantArray("full", (self.k_dim,), self.k_dim**-0.5),
        )
        self.cumsum_T = DerivedConstant(
            "text.gdn.cumsum_T", (64, 64), "float16", ConstantArray("cumsum_T", (64, 64))
        )
        self.mask_incl = DerivedConstant(
            "text.gdn.mask_incl", (64, 64), "float16", ConstantArray("mask_incl", (64, 64))
        )
        self.neg_mask_strict = DerivedConstant(
            "text.gdn.neg_mask_strict", (64, 64), "float16", ConstantArray("neg_mask_strict", (64, 64))
        )
        eye_batches = self.num_v_heads * self.num_chunks * 8
        self.eye8 = DerivedConstant(
            "text.gdn.eye8", (eye_batches, 8, 8), "float16", ConstantArray("eye", (eye_batches, 8, 8))
        )
        self.chunk_inverse = GDRBlockTriInverse(chunk_size=64, block_size=8)
        self.chunk_scan = GDRChunkScan(
            num_chunks=self.num_chunks,
            num_heads=self.num_v_heads,
            k_head_dim=self.k_dim,
            v_head_dim=self.v_dim,
            chunk_size=64,
        )

    def forward(self, hidden: Tensor, linear_attn_mask: Tensor, recurrent_state: Tensor) -> Tensor:
        s = self.seq_len
        nv, dk, dv, nc = self.num_v_heads, self.k_dim, self.v_dim, self.num_chunks
        mask = reshape(linear_attn_mask, (1, s, 1))
        hidden = mul(hidden, mask)

        mixed_qkv = transpose(self.in_proj_qkv(hidden), (0, 2, 1))
        z = reshape(self.in_proj_z(hidden), (1, s, nv, dv))
        beta = mul(sigmoid(self.in_proj_b(hidden)), mask)
        a_exp = mul(exp(reshape(self.A_log.value(), (1, 1, nv))), -1.0)
        g = mul(mul(a_exp, softplus(add(self.in_proj_a(hidden), reshape(self.dt_bias.value(), (1, 1, nv))))), mask)

        history = concat((self.zero_conv.value(), mixed_qkv), dim=2)
        conv = mul(transpose(silu(self.conv1d(history)), (0, 2, 1)), mask)

        query = reshape(Slice(2, 0, self.key_dim)(conv), (1, s, self.num_k_heads, dk))
        key = reshape(Slice(2, self.key_dim, 2 * self.key_dim)(conv), (1, s, self.num_k_heads, dk))
        value = reshape(Slice(2, 2 * self.key_dim, self.conv_dim)(conv), (1, s, nv, dv))

        l2 = RMSNorm(dk, eps=self.qk_eps)
        qk_w = self.qk_weight.value()
        query = l2(query, qk_w)
        key = l2(key, qk_w)
        if nv != self.num_k_heads:
            groups = nv // self.num_k_heads
            query = repeat_interleave(query, groups, dim=2)
            key = repeat_interleave(key, groups, dim=2)

        mask_qkv = reshape(linear_attn_mask, (1, s, 1, 1))
        query = mul(transpose(mul(query, mask_qkv), (0, 2, 1, 3)), self.chunk_scale)
        key = transpose(mul(key, mask_qkv), (0, 2, 1, 3))
        value = transpose(mul(value, mask_qkv), (0, 2, 1, 3))

        beta = reshape(transpose(beta, (0, 2, 1)), (1, nv, nc, 64, 1))
        query = reshape(query, (1, nv, nc, 64, dk))
        key = reshape(key, (1, nv, nc, 64, dk))
        value = reshape(value, (1, nv, nc, 64, dv))
        k_beta = mul(key, beta)
        v_beta = mul(value, beta)

        g = reshape(transpose(g, (0, 2, 1)), (1, nv, nc, 64))
        g = matmul(g, self.cumsum_T.value())
        mask_incl = self.mask_incl.value()
        gi = reshape(g, (1, nv, nc, 64, 1))
        gj = reshape(g, (1, nv, nc, 1, 64))
        decay = mul(exp(mul(sub(gi, gj), mask_incl)), mask_incl)

        inv_in = mul(mul(matmul(k_beta, transpose(key, (0, 1, 2, 4, 3))), decay), self.neg_mask_strict.value())
        inv = self.chunk_inverse(inv_in, self.eye8.value())
        v_new = matmul(inv, v_beta)
        k_cum = matmul(inv, mul(k_beta, reshape(exp(g), (1, nv, nc, 64, 1))))

        core = self.chunk_scan(query, key, v_new, k_cum, decay, mask_incl, g, recurrent_state)
        core = transpose(reshape(core, (1, nv, s, dv)), (0, 2, 1, 3))
        core = mul(self.norm(core), silu(z))
        return mul(self.out_proj(reshape(core, (1, s, self.value_dim))), mask)


class MOSSFullAttention(nn.Module):
    def __init__(self, config: TextConfig, seq_len: int, bits: int) -> None:
        self.seq_len = seq_len
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        h = config.hidden_size
        self.q_proj = nn.Linear(h, self.heads * self.head_dim * 2, bits=bits, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, h, bits=bits, bias=False)
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden: Tensor,
        attention_mask: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:
        s, h, kvh, hd, rd = self.seq_len, self.heads, self.kv_heads, self.head_dim, self.rotary_dim
        qg = reshape(self.q_proj(hidden), (1, s, h, 2 * hd))
        query = self.q_norm(Slice(3, 0, hd)(qg))
        gate = reshape(Slice(3, hd, 2 * hd)(qg), (1, s, h * hd))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, s, kvh, hd)))
        value = transpose(reshape(self.v_proj(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))

        query = transpose(query, (0, 2, 1, 3))
        key = transpose(key, (0, 2, 1, 3))
        q_rot = RoPE()(Slice(3, 0, rd)(query), cos, sin)
        k_rot = RoPE()(Slice(3, 0, rd)(key), cos, sin)
        query = mul(concat((q_rot, Slice(3, rd, hd)(query)), dim=3), hd**-0.5)
        key = transpose(concat((k_rot, Slice(3, rd, hd)(key)), dim=3), (0, 1, 3, 2))

        groups = h // kvh
        scores = MaskedAdd()(group_matmul(query, key, groups, precision=HMFP(8, 8)), attention_mask)
        probs = softmax(scores, dim=-1)
        attended = group_matmul(probs, value, groups, precision=HMFP(8, 8))
        out = reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd))
        return self.o_proj(mul(out, sigmoid(gate)))


class MOSSQwenMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class MOSSLinearLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        seq_len: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.linear_attn = MOSSLinearAttention(config, seq_len, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MOSSQwenMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, linear_attn_mask: Tensor, recurrent_state: Tensor) -> Tensor:
        hidden = add(hidden, self.linear_attn(self.input_layernorm(hidden), linear_attn_mask, recurrent_state))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class MOSSFullLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        seq_len: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MOSSFullAttention(config, seq_len, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MOSSQwenMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(
        self, hidden: Tensor, attention_mask: Tensor, cos: Tensor, sin: Tensor
    ) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), attention_mask, cos, sin))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class MOSSTextProjEntry(nn.Model):
    def __init__(self, text_cfg: TextConfig, proj_cfg: TextProjectionConfig, seq_len: int, bits: int) -> None:
        self.seq_len = seq_len
        self.norm = Qwen35RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        self.proj = nn.Linear(proj_cfg.text_dim, proj_cfg.dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("language_model.norm.weight", (TensorTransform.add(1),)),
                "proj.weight": CheckpointBinding("text_embedder.proj.weight"),
                "proj.bias": CheckpointBinding("text_embedder.proj.bias"),
            }
        )

    def forward(self, hidden: Tensor, linear_attn_mask: Tensor) -> tuple[Tensor, Tensor]:
        projected = self.proj(self.norm(hidden))
        mask = mul(sub(reshape(linear_attn_mask, (1, 1, 1, self.seq_len)), 1.0), 65504.0)
        return projected, mask


class MOSSTextProjBlock(nn.Model):
    def __init__(self, config: TextProjectionConfig, seq_len: int, bits: int) -> None:
        self.seq_len = seq_len
        self.dim = config.dim
        self.heads = config.num_heads
        self.head_dim = config.head_dim

        self.text_cos = DerivedConstant(
            "text_proj.rope.cos",
            (1, seq_len, 1, self.head_dim),
            "float16",
            TextProjRopeTable(seq_len, self.head_dim, config.rope_base, False),
        )
        self.text_sin = DerivedConstant(
            "text_proj.rope.sin",
            (1, seq_len, 1, self.head_dim),
            "float16",
            TextProjRopeTable(seq_len, self.head_dim, config.rope_base, True),
        )
        self.norm1 = nn.RMSNorm(config.dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(config.dim, eps=1e-6)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q_proj = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.k_proj = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.v_proj = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.proj = nn.Linear(config.dim, config.dim, bits=bits, bias=True)
        self.ffn_up = nn.Linear(config.dim, config.ffn_dim, bits=bits, bias=True)
        self.ffn_gate = nn.Linear(config.dim, config.ffn_dim, bits=bits, bias=True)
        self.ffn_down = nn.Linear(config.ffn_dim, config.dim, bits=bits, bias=True)

        d = config.dim
        self.set_checkpoint_bindings(
            {
                "q_proj.weight": CheckpointBinding("qkv.weight", (TensorTransform.narrow(axis=0, start=0, length=d),)),
                "q_proj.bias": CheckpointBinding("qkv.bias", (TensorTransform.narrow(axis=0, start=0, length=d),)),
                "k_proj.weight": CheckpointBinding("qkv.weight", (TensorTransform.narrow(axis=0, start=d, length=d),)),
                "k_proj.bias": CheckpointBinding("qkv.bias", (TensorTransform.narrow(axis=0, start=d, length=d),)),
                "v_proj.weight": CheckpointBinding(
                    "qkv.weight", (TensorTransform.narrow(axis=0, start=2 * d, length=d),)
                ),
                "v_proj.bias": CheckpointBinding("qkv.bias", (TensorTransform.narrow(axis=0, start=2 * d, length=d),)),
            }
        )

    def forward(self, hidden: Tensor, text_attention_mask: Tensor) -> Tensor:
        s, h, hd = self.seq_len, self.heads, self.head_dim
        y = self.norm1(hidden)
        q = self.q_norm(reshape(self.q_proj(y), (1, s, h, hd)))
        k = self.k_norm(reshape(self.k_proj(y), (1, s, h, hd)))
        v = transpose(reshape(self.v_proj(y), (1, s, h, hd)), (0, 2, 1, 3))
        cos, sin = self.text_cos.value(), self.text_sin.value()
        q = mul(transpose(RoPE()(q, cos, sin), (0, 2, 1, 3)), hd**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 2, 3, 1))
        scores = MaskedAdd()(matmul(q, k, precision=HMFP(8, 8)), text_attention_mask)
        probs = softmax(scores, dim=-1)
        attended = matmul(probs, v, precision=HMFP(8, 8))
        attn_out = self.proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, s, self.dim)))
        hidden = add(hidden, attn_out)

        y2 = self.norm2(hidden)
        return add(hidden, self.ffn_down(_situ(self.ffn_up(y2), self.ffn_gate(y2))))


def build_text_encoder(
    text_config: TextConfig,
    proj_config: TextProjectionConfig,
    *,
    text_length: int = 1024,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if text_length < 64 or text_length % 64:
        raise ValueError("MOSS Image text_length must be a positive multiple of 64")
    linear_indices = text_config.linear_indices

    builder = GraphBuilder(bits)
    linear_layer = MOSSLinearLayer(text_config, text_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
    full_layer = MOSSFullLayer(text_config, text_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
    layer_stages = [
        builder.stage(
            linear_layer if kind == "linear_attention" else full_layer,
            "language_model.layers",
            indices=(layer_idx,),
        )
        for layer_idx, kind in enumerate(text_config.layer_types)
    ]
    proj_entry = builder.stage(MOSSTextProjEntry(text_config, proj_config, text_length, bits))
    proj_blocks = builder.stage(
        MOSSTextProjBlock(proj_config, text_length, bits),
        "text_embedder.blocks",
        indices=range(proj_config.num_blocks),
    )

    state_spec = tir.TensorSpec(
        (
            1,
            text_config.linear_num_value_heads,
            text_config.linear_key_head_dim,
            text_config.linear_value_head_dim,
        )
    )
    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, text_length, text_config.hidden_size)),
        "attention_mask": tir.TensorSpec((1, 1, text_length, text_length)),
        "linear_attn_mask": tir.TensorSpec((1, text_length)),
        "cos": tir.TensorSpec((1, 1, text_length, text_config.rotary_dim)),
        "sin": tir.TensorSpec((1, 1, text_length, text_config.rotary_dim)),
    }
    for i in range(len(linear_indices)):
        inputs[f"past_recurrent_state_{i}"] = state_spec

    graph = tir.GraphBuilder(inputs)
    inputs_embeds, attention_mask, linear_attn_mask, cos, sin, *states = graph.inputs
    hidden = inputs_embeds
    state_cursor = 0
    for kind, stage in zip(text_config.layer_types, layer_stages, strict=True):
        if kind == "linear_attention":
            hidden = graph.call(stage, hidden, linear_attn_mask, states[state_cursor], outputs=(hidden,))
            state_cursor += 1
        else:
            hidden = graph.call(stage, hidden, attention_mask, cos, sin, outputs=(hidden,))
    projected, text_mask = graph.call(proj_entry, hidden, linear_attn_mask, outputs=2)
    with graph.loop(proj_config.num_blocks):
        projected = graph.call(proj_blocks, projected, text_mask, outputs=(projected,))
    program = graph.build({"text_tokens": projected})

    return builder.finish(
        f"text_encoder_{text_length}",
        "text_encoder",
        program,
        inputs,
        {"text_tokens": tir.TensorSpec((1, text_length, proj_config.dim))},
    )
