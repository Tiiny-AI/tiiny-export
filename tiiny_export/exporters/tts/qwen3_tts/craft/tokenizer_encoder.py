"""Craft Mimi transformer graph for Qwen3-TTS 12Hz tokenizer_encoder."""

from __future__ import annotations

import math

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    component,
    define,
    gelu,
    mul,
    nn,
    program,
    reshape,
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

from .config import Qwen3TTSTokenizerEncoderCraftConfig
from .talker import Qwen3RopeTable, qwen3_linear


class MimiEncoderAttention(nn.Module):
    """Mimi multi-head causal attention with 1D RoPE and KV cache (no Q/K bias)."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerEncoderCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = sequence_length
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = qwen3_linear(cfg.hidden_size, q_dim, bias=False, bits=attention_bits)
        self.k_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=False, bits=attention_bits)
        self.v_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=False, bits=attention_bits)
        self.o_proj = qwen3_linear(q_dim, cfg.hidden_size, bias=False, bits=attention_bits)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        # Preserve reference-audio codes with wider transient Q/P. K/V retain the streaming cache format.
        query_bits = 16 if attention_bits == 8 else qkvp_bits
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
            q_bits=query_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=query_bits,
        )

    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.sequence_length
        q = transpose(reshape(self.q_proj(hidden), (1, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin_v = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        q = self.rope(q, cos, sin_v)
        k = self.rope(k, cos, sin_v)

        k = self.cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(q, k, v, past_seq_length=shared.valid, current_input_length=shared.current)
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))


class MimiEncoderLayer(nn.Model):
    """Mimi transformer encoder layer with LayerNorm, LayerScale, and GELU FFN."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerEncoderCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.self_attn = MimiEncoderAttention(
            cfg,
            sequence_length=sequence_length,
            attention_bits=attention_bits,
            qkvp_bits=qkvp_bits,
            cos_table=cos_table,
            sin_table=sin_table,
        )
        self.attn_scale = nn.Parameter((1, 1, cfg.hidden_size))
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.fc1 = qwen3_linear(cfg.hidden_size, cfg.intermediate_size, bias=False, bits=ffn_bits)
        self.fc2 = qwen3_linear(cfg.intermediate_size, cfg.hidden_size, bias=False, bits=ffn_bits)
        self.mlp_scale = nn.Parameter((1, 1, cfg.hidden_size))

        self.set_checkpoint_bindings(
            {
                "attn_scale": CheckpointBinding(
                    "self_attn_layer_scale.scale",
                    (TensorTransform("reshape", (1, 1, cfg.hidden_size)),),
                ),
                "mlp_scale": CheckpointBinding(
                    "mlp_layer_scale.scale",
                    (TensorTransform("reshape", (1, 1, cfg.hidden_size)),),
                ),
                "fc1.weight": CheckpointBinding("mlp.fc1.weight"),
                "fc2.weight": CheckpointBinding("mlp.fc2.weight"),
            }
        )

    @component
    def forward(
        self,
        hidden: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        attended = self.self_attn.forward(self.input_layernorm(hidden), ports, shared)
        hidden = add(hidden, mul(attended, self.attn_scale.value()))
        ffn_out = self.fc2(gelu(self.fc1(self.post_attention_layernorm(hidden))))
        return add(hidden, mul(ffn_out, self.mlp_scale.value()))


class MimiEncoderModel(nn.Module):
    """Full KV-cached Qwen3-TTS Mimi transformer encoder."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerEncoderCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        qkvp_bits: int = 8,
    ) -> None:
        cos_table = DerivedConstant(
            f"qwen3_tts.tok_enc.cos.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            Qwen3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"qwen3_tts.tok_enc.sin.c{context_length}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (context_length, cfg.head_dim),
            "float16",
            Qwen3RopeTable(context_length, cfg.head_dim, cfg.rope_theta, True),
        )
        self.layers = nn.ModuleList(
            (
                MimiEncoderLayer(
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
            checkpoint="encoder.encoder_transformer.layers",
        )

    @program
    def forward(
        self,
        input_embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = input_embeds
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, cache, shared)
        return {"code_frames": hidden}


def define_qwen3_tts_tokenizer_encoder(
    cfg: Qwen3TTSTokenizerEncoderCraftConfig,
    *,
    sequence_length: int = 256,
    context_length: int = 2048,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    """Trace Qwen3-TTS Mimi transformer encoder into a ``ProgramDefinition``."""
    model = MimiEncoderModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        qkvp_bits=qkvp_bits,
    )
    kv_shape = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    return define(model, tir.TensorSpec((1, sequence_length, cfg.hidden_size)), caches, shared)


def build_qwen3_tts_tokenizer_encoder_spec(
    cfg: Qwen3TTSTokenizerEncoderCraftConfig,
    *,
    graph_name: str,
    sequence_length: int = 256,
    context_length: int = 2048,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    qkvp_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    """Build ``CraftGraphSpec`` for ``tokenizer_encoder``."""
    defn = define_qwen3_tts_tokenizer_encoder(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        qkvp_bits=qkvp_bits,
        cache_hmfp=cache_hmfp,
    )
    return CraftGraphSpec(
        component="tokenizer_encoder",
        bucket="__default__",
        name=graph_name,
        weight_group="tokenizer_encoder",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(num_layers=cfg.num_hidden_layers, cache_hmfp=cache_hmfp),
        inputs={
            "input_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
            "past_seq_length": tir.TensorSpec((1,), "int32"),
            "current_input_length": tir.TensorSpec((1,), "int32"),
        },
        outputs={
            "code_frames": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
        },
    )
