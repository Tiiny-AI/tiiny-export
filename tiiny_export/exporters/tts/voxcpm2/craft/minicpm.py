"""Craft MiniCPM4 KV-cached LM and reusable attention/FFN layers for VoxCPM2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    QuantizationPolicy,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    define,
    group_matmul,
    mul,
    nn,
    program,
    reshape,
    silu,
    softmax,
    tanh,
    transpose,
)
from tiiny_export.exporters.common.craft import (
    CachePorts,
    CraftGraphSpec,
    SharedPorts,
    default_llm_build_options,
    kv_cache_ports,
    shared_length_ports,
)

from .config import VoxCPM2MiniCPMConfig


def make_linear(in_features: int, out_features: int, *, bias: bool, bits: int, lm_prefill: bool = False) -> nn.Linear:
    # The feature encoder, FSQ feedback and Euler solver repeatedly consume each other's outputs.
    # Wider activations reduce drift. LM prefill keeps A8 to avoid its measured latency penalty.
    activation = ActivationQuantization(bits=16 if bits == 8 and not lm_prefill else 8)
    precision = QuantizationPolicy(activations=activation)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits, precision=precision)


@dataclass(frozen=True)
class VoxCPM2LongRopeTable:
    """FP32-computed MiniCPM4 LongRoPE cos/sin table quantized to FP16."""

    length: int
    head_dim: int
    rope_theta: float
    max_position_embeddings: int
    original_max_position_embeddings: int
    short_factor: tuple[float, ...]
    long_factor: tuple[float, ...]
    sine: bool

    def build(self) -> np.ndarray:
        scale = self.max_position_embeddings / self.original_max_position_embeddings
        scaling_factor = math.sqrt(1.0 + math.log(scale) / math.log(self.original_max_position_embeddings))
        is_long = self.max_position_embeddings > self.original_max_position_embeddings
        factors = np.array(self.long_factor if is_long else self.short_factor, dtype=np.float32)
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        t = np.arange(self.length, dtype=np.float32)
        freqs = np.outer(t, 1.0 / factors) * inv_freq[None, :]
        angles = np.concatenate((freqs, freqs), axis=-1)
        values = (np.sin(angles) if self.sine else np.cos(angles)) * scaling_factor
        table = values.astype(np.float16).reshape(1, 1, self.length, self.head_dim)
        return np.ascontiguousarray(table)


def _make_rope_constants(
    cfg: VoxCPM2MiniCPMConfig, *, length: int, tag: str
) -> tuple[DerivedConstant, DerivedConstant] | None:
    if cfg.no_rope:
        return None
    recipe_kwargs = dict(
        length=length,
        head_dim=cfg.head_dim,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        original_max_position_embeddings=cfg.rope_scaling.original_max_position_embeddings,
        short_factor=cfg.rope_scaling.short_factor,
        long_factor=cfg.rope_scaling.long_factor,
    )
    cos = DerivedConstant(
        f"voxcpm2.{tag}.rope.cos.l{length}.d{cfg.head_dim}",
        (1, 1, length, cfg.head_dim),
        "float16",
        VoxCPM2LongRopeTable(sine=False, **recipe_kwargs),
    )
    sin = DerivedConstant(
        f"voxcpm2.{tag}.rope.sin.l{length}.d{cfg.head_dim}",
        (1, 1, length, cfg.head_dim),
        "float16",
        VoxCPM2LongRopeTable(sine=True, **recipe_kwargs),
    )
    return cos, sin


class VoxCPM2MiniCPMCachedAttention(nn.Module):
    """MiniCPM4 causal GQA attention with KVCache and optional LongRoPE."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant | None,
        sin_table: DerivedConstant | None,
    ) -> None:
        self.sequence_length = sequence_length
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        linear = partial(make_linear, bias=False, bits=attention_bits, lm_prefill=sequence_length > 1)
        self.q_proj = linear(cfg.hidden_size, q_dim)
        self.k_proj = linear(cfg.hidden_size, kv_dim)
        self.v_proj = linear(cfg.hidden_size, kv_dim)
        self.o_proj = linear(q_dim, cfg.hidden_size)

        self.rope = RoPE() if cos_table is not None and sin_table is not None else None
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
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.sequence_length
        query = transpose(reshape(self.q_proj(hidden), (1, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        key = transpose(reshape(self.k_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        if self.rope is not None and self.cos_table is not None and self.sin_table is not None:
            cos = DynamicSlice(seq, 2)(self.cos_table.value(), shared.valid)
            sin = DynamicSlice(seq, 2)(self.sin_table.value(), shared.valid)
            query = self.rope(query, cos, sin)
            key = self.rope(key, cos, sin)

        keys = self.cache(key, ports.key, valid_length=shared.valid, current_length=shared.current)
        values = self.cache(value, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(
            query, keys, values, past_seq_length=shared.valid, current_input_length=shared.current
        )
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))


class VoxCPM2MiniCPMStaticAttention(nn.Module):
    """Bidirectional MiniCPM4 GQA attention for fixed-length local encoder and DiT blocks."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        batch_size: int,
        seq_len: int,
        attention_bits: int,
        cos_table: DerivedConstant | None,
        sin_table: DerivedConstant | None,
        merge_qkv: bool,
    ) -> None:
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.groups = cfg.num_kv_groups
        self.scale = cfg.head_dim**-0.5
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        linear = partial(make_linear, bias=False, bits=attention_bits)
        self.merge_qkv = merge_qkv
        if merge_qkv:
            self.qkv_proj = linear(cfg.hidden_size, q_dim + 2 * kv_dim)
            self.set_checkpoint_bindings(
                {
                    "qkv_proj.weight": CheckpointBinding(
                        ("q_proj.weight", "k_proj.weight", "v_proj.weight"), (TensorTransform("concat", (0,)),)
                    )
                }
            )
            self.output_shape = (1, batch_size * seq_len, q_dim)
        else:
            self.q_proj = linear(cfg.hidden_size, q_dim)
            self.k_proj = linear(cfg.hidden_size, kv_dim)
            self.v_proj = linear(cfg.hidden_size, kv_dim)
            self.output_shape = (batch_size, seq_len, q_dim)
        self.o_proj = linear(q_dim, cfg.hidden_size)
        self.rope = RoPE() if cos_table is not None and sin_table is not None else None

    def forward(self, hidden: Tensor) -> Tensor:
        bsz, seq = self.batch_size, self.seq_len
        if self.merge_qkv:
            # Restore independent sequences before RoPE and attention, including the two CFG branches.
            qk_heads = self.num_heads + self.num_kv_heads
            heads = qk_heads + self.num_kv_heads
            packed = reshape(self.qkv_proj(hidden), (bsz, seq, heads, self.head_dim))
            packed = transpose(packed, (0, 2, 1, 3))
            qk = Slice(1, 0, qk_heads)(packed)
            v = Slice(1, qk_heads, heads)(packed)
            if self.rope is not None:
                qk = self.rope(qk, self.cos_table.value(), self.sin_table.value())
            q = Slice(1, 0, self.num_heads)(qk)
            k = Slice(1, self.num_heads, qk_heads)(qk)
        else:
            q = transpose(reshape(self.q_proj(hidden), (bsz, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
            k = transpose(reshape(self.k_proj(hidden), (bsz, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
            v = transpose(reshape(self.v_proj(hidden), (bsz, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
            if self.rope is not None:
                cos, sin = self.cos_table.value(), self.sin_table.value()
                q = self.rope(q, cos, sin)
                k = self.rope(k, cos, sin)

        q = mul(q, self.scale)
        scores = group_matmul(q, transpose(k, (0, 1, 3, 2)), self.groups, precision=None)
        weights = softmax(scores, dim=-1)
        out = group_matmul(weights, v, self.groups, precision=None)
        return self.o_proj(reshape(transpose(out, (0, 2, 1, 3)), self.output_shape))


class VoxCPM2MiniCPMMLP(nn.Module):
    """MiniCPM4 SwiGLU feed-forward block."""

    def __init__(self, cfg: VoxCPM2MiniCPMConfig, *, ffn_bits: int, lm_prefill: bool = False) -> None:
        linear = partial(make_linear, bias=False, bits=ffn_bits, lm_prefill=lm_prefill)
        self.gate_proj = linear(cfg.hidden_size, cfg.intermediate_size)
        self.up_proj = linear(cfg.hidden_size, cfg.intermediate_size)
        self.down_proj = linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class VoxCPM2CachedLayer(nn.Model):
    """Cached MiniCPM4 decoder layer with MuP residual scaling."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant | None,
        sin_table: DerivedConstant | None,
    ) -> None:
        self.mup_scale = cfg.mup_residual_scale
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = VoxCPM2MiniCPMCachedAttention(
            cfg,
            sequence_length=sequence_length,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = VoxCPM2MiniCPMMLP(cfg, ffn_bits=ffn_bits, lm_prefill=sequence_length > 1)

    def _residual(self, residual: Tensor, delta: Tensor) -> Tensor:
        if self.mup_scale != 1.0:
            return add(residual, mul(delta, self.mup_scale))
        return add(residual, delta)

    @component
    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        attended = self.self_attn.forward(self.input_layernorm(hidden), ports, shared)
        hidden = self._residual(hidden, attended)
        ffn_out = self.mlp.forward(self.post_attention_layernorm(hidden))
        return self._residual(hidden, ffn_out)


class VoxCPM2StaticLayer(nn.Model):
    """Bidirectional MiniCPM4 layer for GraphBuilder loops (feat_encoder and DiT)."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        batch_size: int,
        seq_len: int,
        attention_bits: int,
        ffn_bits: int,
        rope_tag: str,
        merge_qkv: bool = False,
    ) -> None:
        self.mup_scale = cfg.mup_residual_scale
        self.hidden_shape = (batch_size, seq_len, cfg.hidden_size)
        self.flat_shape = (1, batch_size * seq_len, cfg.hidden_size) if merge_qkv else None
        rope_tables = _make_rope_constants(cfg, length=seq_len, tag=rope_tag)
        cos_table, sin_table = rope_tables if rope_tables is not None else (None, None)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = VoxCPM2MiniCPMStaticAttention(
            cfg,
            batch_size=batch_size,
            seq_len=seq_len,
            attention_bits=attention_bits,
            cos_table=cos_table,
            sin_table=sin_table,
            merge_qkv=merge_qkv,
        )
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = VoxCPM2MiniCPMMLP(cfg, ffn_bits=ffn_bits)

    def _residual(self, residual: Tensor, delta: Tensor) -> Tensor:
        if self.mup_scale != 1.0:
            return add(residual, mul(delta, self.mup_scale))
        return add(residual, delta)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.flat_shape is not None:
            hidden = reshape(hidden, self.flat_shape)
        attended = self.self_attn.forward(self.input_layernorm(hidden))
        hidden = self._residual(hidden, attended)
        ffn_out = self.mlp.forward(self.post_attention_layernorm(hidden))
        hidden = self._residual(hidden, ffn_out)
        return reshape(hidden, self.hidden_shape) if self.flat_shape is not None else hidden


class VoxCPM2BaseLMPrefillHead(nn.Model):
    """Base LM final RMSNorm + FSQ tanh bottleneck returning both raw and FSQ hidden."""

    def __init__(self, cfg: VoxCPM2MiniCPMConfig, *, fsq_latent_dim: int, head_bits: int) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fsq_in_proj = make_linear(cfg.hidden_size, fsq_latent_dim, bias=True, bits=head_bits, lm_prefill=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("base_lm.norm.weight", absolute=True),
                "fsq_in_proj.weight": CheckpointBinding("fsq_layer.in_proj.weight", absolute=True),
                "fsq_in_proj.bias": CheckpointBinding("fsq_layer.in_proj.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        raw = self.norm(hidden)
        return raw, tanh(self.fsq_in_proj(raw))


class VoxCPM2BaseLMDecodeHead(nn.Model):
    """Base LM decode-step final RMSNorm + FSQ tanh bottleneck."""

    def __init__(self, cfg: VoxCPM2MiniCPMConfig, *, fsq_latent_dim: int, head_bits: int) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fsq_in_proj = make_linear(cfg.hidden_size, fsq_latent_dim, bias=True, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("base_lm.norm.weight", absolute=True),
                "fsq_in_proj.weight": CheckpointBinding("fsq_layer.in_proj.weight", absolute=True),
                "fsq_in_proj.bias": CheckpointBinding("fsq_layer.in_proj.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return tanh(self.fsq_in_proj(self.norm(hidden)))


class VoxCPM2BaseLMModel(nn.Module):
    """Full KV-cached VoxCPM2 Base LM + FSQ in_proj."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        fsq_latent_dim: int,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
    ) -> None:
        self.prefill = sequence_length > 1
        rope_tables = _make_rope_constants(cfg, length=context_length, tag=f"base_lm.c{context_length}")
        cos_table, sin_table = rope_tables if rope_tables is not None else (None, None)
        self.layers = nn.ModuleList(
            (
                VoxCPM2CachedLayer(
                    cfg,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for _ in range(cfg.num_hidden_layers)
            ),
            checkpoint="base_lm.layers",
        )
        self.head = (
            VoxCPM2BaseLMPrefillHead(cfg, fsq_latent_dim=fsq_latent_dim, head_bits=head_bits)
            if self.prefill
            else VoxCPM2BaseLMDecodeHead(cfg, fsq_latent_dim=fsq_latent_dim, head_bits=head_bits)
        )

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        if self.prefill:
            raw_hidden, fsq_hidden = self.head(hidden)
            return {"raw_hidden_states": raw_hidden, "base_fsq_hidden": fsq_hidden}
        return {"base_fsq_hidden": self.head(hidden)}


class VoxCPM2ResidualEntry(nn.Model):
    """Concatenate base_hidden_states and residual_feat_embed and project with fusion_concat_proj."""

    def __init__(self, hidden_size: int, *, head_bits: int, lm_prefill: bool) -> None:
        self.fusion_concat_proj = make_linear(
            hidden_size * 2, hidden_size, bias=True, bits=head_bits, lm_prefill=lm_prefill
        )
        self.set_checkpoint_bindings(
            {
                "fusion_concat_proj.weight": CheckpointBinding("fusion_concat_proj.weight", absolute=True),
                "fusion_concat_proj.bias": CheckpointBinding("fusion_concat_proj.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, base_hidden_states: Tensor, residual_feat_embed: Tensor) -> Tensor:
        return self.fusion_concat_proj(concat((base_hidden_states, residual_feat_embed), dim=-1))


class VoxCPM2ResidualNorm(nn.Model):
    """Final RMSNorm for VoxCPM2 Residual LM."""

    def __init__(self, cfg: VoxCPM2MiniCPMConfig) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.set_checkpoint_bindings({"norm.weight": CheckpointBinding("residual_lm.norm.weight", absolute=True)})

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.norm(hidden)


class VoxCPM2ResidualLMModel(nn.Module):
    """Full KV-cached VoxCPM2 Residual Acoustic LM."""

    def __init__(
        self,
        cfg: VoxCPM2MiniCPMConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
    ) -> None:
        rope_tables = _make_rope_constants(cfg, length=context_length, tag=f"res_lm.c{context_length}")
        cos_table, sin_table = rope_tables if rope_tables is not None else (None, None)
        self.entry = VoxCPM2ResidualEntry(cfg.hidden_size, head_bits=head_bits, lm_prefill=sequence_length > 1)
        self.layers = nn.ModuleList(
            (
                VoxCPM2CachedLayer(
                    cfg,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for _ in range(cfg.num_hidden_layers)
            ),
            checkpoint="residual_lm.layers",
        )
        self.exit_norm = VoxCPM2ResidualNorm(cfg)

    @program
    def forward(
        self,
        base_hidden_states: Tensor,
        residual_feat_embed: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = self.entry(base_hidden_states, residual_feat_embed)
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return {"residual_hidden_states": self.exit_norm(hidden)}


def define_voxcpm2_base_lm(
    cfg: VoxCPM2MiniCPMConfig,
    *,
    fsq_latent_dim: int,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    """Trace VoxCPM2 Base LM into a ``ProgramDefinition``."""
    model = VoxCPM2BaseLMModel(
        cfg,
        fsq_latent_dim=fsq_latent_dim,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    return define(model, tir.TensorSpec((1, sequence_length, cfg.hidden_size)), caches, shared)


def define_voxcpm2_residual_lm(
    cfg: VoxCPM2MiniCPMConfig,
    *,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    """Trace VoxCPM2 Residual LM into a ``ProgramDefinition``."""
    model = VoxCPM2ResidualLMModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    emb_spec = tir.TensorSpec((1, sequence_length, cfg.hidden_size))
    return define(model, emb_spec, emb_spec, caches, shared)


def build_voxcpm2_base_lm_spec(
    cfg: VoxCPM2MiniCPMConfig,
    *,
    fsq_latent_dim: int,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    """Build ``CraftGraphSpec`` for ``text_llm_base_lm`` bucket."""
    defn = define_voxcpm2_base_lm(
        cfg,
        fsq_latent_dim=fsq_latent_dim,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        cache_hmfp=cache_hmfp,
    )
    outputs = {"base_fsq_hidden": tir.TensorSpec((1, sequence_length, fsq_latent_dim))}
    if sequence_length > 1:
        outputs = {
            "raw_hidden_states": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            **outputs,
        }
    return CraftGraphSpec(
        component="text_llm_base_lm",
        bucket=sequence_length,
        name=graph_name,
        weight_group="text_llm_base_lm",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
        ),
        inputs={
            "inputs_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs=outputs,
    )


def build_voxcpm2_residual_lm_spec(
    cfg: VoxCPM2MiniCPMConfig,
    *,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    """Build ``CraftGraphSpec`` for ``text_llm_residual_lm`` bucket."""
    defn = define_voxcpm2_residual_lm(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=qkvp_bits,
        cache_hmfp=cache_hmfp,
    )
    return CraftGraphSpec(
        component="text_llm_residual_lm",
        bucket=sequence_length,
        name=graph_name,
        weight_group="text_llm_residual_lm",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
        ),
        inputs={
            "base_hidden_states": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "residual_feat_embed": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs={
            "residual_hidden_states": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
        },
    )
