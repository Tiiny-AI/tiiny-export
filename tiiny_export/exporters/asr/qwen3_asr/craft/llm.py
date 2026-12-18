"""Native Craft graph builder for Qwen3-ASR Thinker LLM (embedded inputs)."""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    Tensor,
    WeightQuantization,
    add,
    component,
    define,
    mul,
    nn,
    program,
    reshape,
    silu,
    sub,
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

from .config import Qwen3ASRLLMCraftConfig


@dataclass(frozen=True)
class Qwen3RopeTable:
    length: int
    head_dim: int
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        phase = np.outer(np.arange(self.length, dtype=np.float32), inv_freq)
        angles = np.concatenate((phase, phase), axis=-1)
        table = (np.sin(angles) if self.sine else np.cos(angles)).astype(np.float16)
        return np.ascontiguousarray(table)


def _precision(bits: int, act_bits: int) -> QuantizationPolicy:
    return QuantizationPolicy(weights=WeightQuantization(bits), activations=ActivationQuantization(bits=act_bits))


class Qwen3ASRDecoderLayer(nn.Model):
    def __init__(
        self,
        cfg: Qwen3ASRLLMCraftConfig,
        *,
        layer_idx: int,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int,
        act_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        attn_policy = _precision(attention_bits, act_bits)
        ffn_policy = _precision(ffn_bits, act_bits)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=cfg.attention_bias, precision=attn_policy)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, precision=attn_policy)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=cfg.attention_bias, precision=attn_policy)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=cfg.attention_bias, precision=attn_policy)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = RoPE()
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )

        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, precision=ffn_policy)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, precision=ffn_policy)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, precision=ffn_policy)

        p = f"thinker.model.layers.{layer_idx}"
        bindings = {
            "input_layernorm.weight": CheckpointBinding(f"{p}.input_layernorm.weight", absolute=True),
            "q_proj.weight": CheckpointBinding(f"{p}.self_attn.q_proj.weight", absolute=True),
            "k_proj.weight": CheckpointBinding(f"{p}.self_attn.k_proj.weight", absolute=True),
            "v_proj.weight": CheckpointBinding(f"{p}.self_attn.v_proj.weight", absolute=True),
            "o_proj.weight": CheckpointBinding(f"{p}.self_attn.o_proj.weight", absolute=True),
            "q_norm.weight": CheckpointBinding(f"{p}.self_attn.q_norm.weight", absolute=True),
            "k_norm.weight": CheckpointBinding(f"{p}.self_attn.k_norm.weight", absolute=True),
            "post_attention_layernorm.weight": CheckpointBinding(f"{p}.post_attention_layernorm.weight", absolute=True),
            "gate_proj.weight": CheckpointBinding(f"{p}.mlp.gate_proj.weight", absolute=True),
            "up_proj.weight": CheckpointBinding(f"{p}.mlp.up_proj.weight", absolute=True),
            "down_proj.weight": CheckpointBinding(f"{p}.mlp.down_proj.weight", absolute=True),
        }
        if cfg.attention_bias:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                bindings[f"{name}.bias"] = CheckpointBinding(f"{p}.self_attn.{name}.bias", absolute=True)
        self.set_checkpoint_bindings(bindings)

    @component(checkpoint="")
    def forward(self, hidden: Tensor, ports: CachePorts[Tensor], shared: SharedPorts[Tensor]) -> Tensor:
        seq = self.sequence_length
        normed = self.input_layernorm(hidden)
        q = transpose(self.q_norm(reshape(self.q_proj(normed), (1, seq, self.num_heads, self.head_dim))), (0, 2, 1, 3))
        k = transpose(
            self.k_norm(reshape(self.k_proj(normed), (1, seq, self.num_kv_heads, self.head_dim))), (0, 2, 1, 3)
        )
        v = transpose(reshape(self.v_proj(normed), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        q = self.rope(q, cos, sin)
        k = self.rope(k, cos, sin)

        k = self.cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        attended = self.attention(q, k, v, past_seq_length=shared.valid, current_input_length=shared.current)
        attn_out = self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))
        hidden = add(hidden, attn_out)
        ffn_in = self.post_attention_layernorm(hidden)
        ffn_out = self.down_proj(mul(silu(self.gate_proj(ffn_in)), self.up_proj(ffn_in)))
        return add(hidden, ffn_out)


class Qwen3ASRLMHead(nn.Model):
    def __init__(
        self,
        cfg: Qwen3ASRLLMCraftConfig,
        *,
        sequence_length: int,
        head_bits: int,
        act_bits: int,
        lm_head_key: str,
        out_features: int | None = None,
        all_logits: bool = False,
    ) -> None:
        self.sequence_length = int(sequence_length)
        self.all_logits = bool(all_logits)
        out_dim = cfg.vocab_size if out_features is None else int(out_features)
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, out_dim, bias=False, precision=_precision(head_bits, act_bits))
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("thinker.model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(lm_head_key, absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, shared: SharedPorts[Tensor]) -> Tensor:
        if self.sequence_length > 1 and not self.all_logits:
            last = DynamicSlice(1, 1)(hidden, sub(shared.current, 1))
        else:
            last = hidden
        return self.lm_head(self.norm(last))


class Qwen3ASRLLMModel(nn.Module):
    def __init__(
        self,
        cfg: Qwen3ASRLLMCraftConfig,
        *,
        sequence_length: int,
        context_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
        act_bits: int = 8,
        lm_head_key: str = "thinker.lm_head.weight",
        out_features: int | None = None,
        all_logits: bool = False,
    ) -> None:
        rope_len = max(int(context_length) + int(sequence_length), int(context_length) * 2)
        cos_table = DerivedConstant(
            f"qwen3_asr.llm.cos.l{rope_len}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (rope_len, cfg.head_dim),
            "float16",
            Qwen3RopeTable(rope_len, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"qwen3_asr.llm.sin.l{rope_len}.d{cfg.head_dim}.t{int(cfg.rope_theta)}",
            (rope_len, cfg.head_dim),
            "float16",
            Qwen3RopeTable(rope_len, cfg.head_dim, cfg.rope_theta, True),
        )
        self.layers = nn.ModuleList(
            [
                Qwen3ASRDecoderLayer(
                    cfg,
                    layer_idx=idx,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                    act_bits=act_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for idx in range(cfg.num_hidden_layers)
            ]
        )
        self.head = Qwen3ASRLMHead(
            cfg,
            sequence_length=sequence_length,
            head_bits=head_bits,
            act_bits=act_bits,
            lm_head_key=lm_head_key,
            out_features=out_features,
            all_logits=all_logits,
        )

    @program
    def forward(
        self,
        inputs_embeds: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = inputs_embeds
        for layer, cache in zip(self.layers, caches):
            hidden = layer(hidden, cache, shared)
        logits = self.head(hidden, shared)
        return {"logits": logits}


def define_qwen3_asr_llm(
    cfg: Qwen3ASRLLMCraftConfig,
    *,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
    lm_head_key: str = "thinker.lm_head.weight",
    out_features: int | None = None,
    all_logits: bool = False,
) -> ProgramDefinition:
    model = Qwen3ASRLLMModel(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=8 if cache_hmfp else 16,
        act_bits=act_bits,
        lm_head_key=lm_head_key,
        out_features=out_features,
        all_logits=all_logits,
    )
    kv_spec = (1, cfg.num_key_value_heads, context_length, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_spec, cache_hmfp=cache_hmfp) for _ in range(cfg.num_hidden_layers))
    return define(
        model,
        tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
        caches,
        shared_length_ports(),
    )


def build_qwen3_asr_llm_spec(
    cfg: Qwen3ASRLLMCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    sequence_length: int,
    context_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
    lm_head_key: str = "thinker.lm_head.weight",
    out_features: int | None = None,
    all_logits: bool = False,
) -> CraftGraphSpec:
    defn = define_qwen3_asr_llm(
        cfg,
        sequence_length=sequence_length,
        context_length=context_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        act_bits=act_bits,
        cache_hmfp=cache_hmfp,
        lm_head_key=lm_head_key,
        out_features=out_features,
        all_logits=all_logits,
    )
    inputs = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, cfg.hidden_size)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    out_dim = cfg.vocab_size if out_features is None else int(out_features)
    out_seq = sequence_length if all_logits else 1
    outputs = {"logits": tir.TensorSpec((1, out_seq, out_dim))}
    return CraftGraphSpec(
        component="llm",
        bucket=bucket,
        name=graph_name,
        weight_group="llm",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.num_hidden_layers,
            cache_hmfp=cache_hmfp,
            flash_attention=2,
        ),
        inputs=inputs,
        outputs=outputs,
    )
