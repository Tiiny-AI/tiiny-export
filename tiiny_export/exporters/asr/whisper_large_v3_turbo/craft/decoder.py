"""Craft decoder graph for Whisper-large-v3-turbo (4 decoder layers with self KV-cache + cross-attention)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DynamicSlice,
    FlashAttention,
    ProgramDefinition,
    QuantizationPolicy,
    Slice,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    component,
    define,
    gelu,
    matmul,
    mul,
    nn,
    program,
    reshape,
    softmax,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_llm_build_options,
    kv_cache_ports,
)

from .config import WhisperCraftConfig


T = TypeVar("T")


@dataclass(frozen=True)
class WhisperLayerPorts(Generic[T]):
    key: T
    value: T
    cross_key: T
    cross_value: T


@dataclass(frozen=True)
class WhisperSharedPorts(Generic[T]):
    valid: T
    current: T
    cross_mask: T


def _linear_kw(in_features: int, bits: int, act_bits: int = 8) -> dict[str, Any]:
    if bits < 16 and in_features % 64 == 0:
        return {
            "precision": QuantizationPolicy(
                weights=WeightQuantization(bits),
                activations=ActivationQuantization(bits=act_bits),
            )
        }
    return {"precision": None}


class WhisperDecoderLayer(nn.Model):
    def __init__(
        self,
        cfg: WhisperCraftConfig,
        *,
        layer_idx: int,
        sequence_length: int,
        attention_bits: int,
        ffn_bits: int,
        qkvp_bits: int = 8,
        act_bits: int = 8,
    ) -> None:
        self.seq = int(sequence_length)
        self.d_model = cfg.d_model
        self.heads = cfg.decoder_attention_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        attn_kw = _linear_kw(cfg.d_model, attention_bits, act_bits)
        self.self_attn_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.self_q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.self_k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False, **attn_kw)
        self.self_v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.cache = nn.KVCache()
        self.self_attn = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.heads,
            scale=self.scale,
            is_causal=True,
            q_bits=qkvp_bits,
            k_bits=qkvp_bits,
            v_bits=qkvp_bits,
            p_bits=qkvp_bits,
        )
        self.self_out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)

        self.encoder_attn_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.enc_q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.cross_attn = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.heads,
            scale=self.scale,
            is_causal=False,
            q_bits=16,
            k_bits=16,
            v_bits=16,
            p_bits=16,
        )
        self.enc_out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)

        self.final_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.fc1 = nn.Linear(cfg.d_model, cfg.decoder_ffn_dim, bias=True, **_linear_kw(cfg.d_model, ffn_bits, act_bits))
        self.fc2 = nn.Linear(
            cfg.decoder_ffn_dim, cfg.d_model, bias=True, **_linear_kw(cfg.decoder_ffn_dim, ffn_bits, act_bits)
        )

        p = f"model.decoder.layers.{layer_idx}"
        self.set_checkpoint_bindings(
            {
                "self_attn_layer_norm.weight": CheckpointBinding(f"{p}.self_attn_layer_norm.weight", absolute=True),
                "self_attn_layer_norm.bias": CheckpointBinding(f"{p}.self_attn_layer_norm.bias", absolute=True),
                "self_q_proj.weight": CheckpointBinding(f"{p}.self_attn.q_proj.weight", absolute=True),
                "self_q_proj.bias": CheckpointBinding(f"{p}.self_attn.q_proj.bias", absolute=True),
                "self_k_proj.weight": CheckpointBinding(f"{p}.self_attn.k_proj.weight", absolute=True),
                "self_v_proj.weight": CheckpointBinding(f"{p}.self_attn.v_proj.weight", absolute=True),
                "self_v_proj.bias": CheckpointBinding(f"{p}.self_attn.v_proj.bias", absolute=True),
                "self_out_proj.weight": CheckpointBinding(f"{p}.self_attn.out_proj.weight", absolute=True),
                "self_out_proj.bias": CheckpointBinding(f"{p}.self_attn.out_proj.bias", absolute=True),
                "encoder_attn_layer_norm.weight": CheckpointBinding(
                    f"{p}.encoder_attn_layer_norm.weight", absolute=True
                ),
                "encoder_attn_layer_norm.bias": CheckpointBinding(f"{p}.encoder_attn_layer_norm.bias", absolute=True),
                "enc_q_proj.weight": CheckpointBinding(f"{p}.encoder_attn.q_proj.weight", absolute=True),
                "enc_q_proj.bias": CheckpointBinding(f"{p}.encoder_attn.q_proj.bias", absolute=True),
                "enc_out_proj.weight": CheckpointBinding(f"{p}.encoder_attn.out_proj.weight", absolute=True),
                "enc_out_proj.bias": CheckpointBinding(f"{p}.encoder_attn.out_proj.bias", absolute=True),
                "final_layer_norm.weight": CheckpointBinding(f"{p}.final_layer_norm.weight", absolute=True),
                "final_layer_norm.bias": CheckpointBinding(f"{p}.final_layer_norm.bias", absolute=True),
                "fc1.weight": CheckpointBinding(f"{p}.fc1.weight", absolute=True),
                "fc1.bias": CheckpointBinding(f"{p}.fc1.bias", absolute=True),
                "fc2.weight": CheckpointBinding(f"{p}.fc2.weight", absolute=True),
                "fc2.bias": CheckpointBinding(f"{p}.fc2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(
        self,
        hidden: Tensor,
        ports: WhisperLayerPorts[Tensor],
        shared: WhisperSharedPorts[Tensor],
    ) -> Tensor:
        h = self.self_attn_layer_norm(hidden)
        q = transpose(reshape(self.self_q_proj(h), (1, self.seq, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.self_k_proj(h), (1, self.seq, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.self_v_proj(h), (1, self.seq, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = self.cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        v = self.cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        self_out = self.self_attn(q, k, v, past_seq_length=shared.valid, current_input_length=shared.current)
        hidden = add(
            hidden, self.self_out_proj(reshape(transpose(self_out, (0, 2, 1, 3)), (1, self.seq, self.d_model)))
        )

        ch = self.encoder_attn_layer_norm(hidden)
        cq = transpose(reshape(self.enc_q_proj(ch), (1, self.seq, self.heads, self.head_dim)), (0, 2, 1, 3))
        cross_scores = add(mul(matmul(cq, transpose(ports.cross_key, (0, 1, 3, 2))), self.scale), shared.cross_mask)
        cross_out = matmul(softmax(cross_scores, dim=3), ports.cross_value)
        hidden = add(
            hidden, self.enc_out_proj(reshape(transpose(cross_out, (0, 2, 1, 3)), (1, self.seq, self.d_model)))
        )

        ffn = self.fc2(gelu(self.fc1(self.final_layer_norm(hidden)), approximate=False))
        return add(hidden, ffn)


class WhisperDecoderHead(nn.Model):
    def __init__(self, cfg: WhisperCraftConfig, *, sequence_length: int, head_bits: int, act_bits: int = 8) -> None:
        self.seq = int(sequence_length)
        self.vocab_size = cfg.vocab_size
        self.padded_vocab = ((cfg.vocab_size + 63) // 64) * 64
        self.layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.lm_head = nn.Linear(
            cfg.d_model, self.padded_vocab, bias=False, **_linear_kw(cfg.d_model, head_bits, act_bits)
        )
        pad_after = self.padded_vocab - cfg.vocab_size
        transforms = (TensorTransform.pad(axis=0, before=0, after=pad_after),) if pad_after > 0 else ()
        self.set_checkpoint_bindings(
            {
                "layer_norm.weight": CheckpointBinding("model.decoder.layer_norm.weight", absolute=True),
                "layer_norm.bias": CheckpointBinding("model.decoder.layer_norm.bias", absolute=True),
                "lm_head.weight": CheckpointBinding("model.decoder.embed_tokens.weight", transforms, absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, shared: WhisperSharedPorts[Tensor]) -> Tensor:
        last = DynamicSlice(1, 1)(hidden, sub(shared.current, 1)) if self.seq > 1 else hidden
        logits = self.lm_head(self.layer_norm(last))
        return Slice(2, 0, self.vocab_size)(logits) if self.padded_vocab > self.vocab_size else logits


class WhisperDecoderPosEmbed(nn.Model):
    def __init__(self, cfg: WhisperCraftConfig, *, sequence_length: int) -> None:
        self.seq = int(sequence_length)
        self.d_model = cfg.d_model
        self.max_pos = cfg.max_target_positions
        self.pos_embed = nn.Parameter(
            (self.max_pos, cfg.d_model),
            binding=CheckpointBinding("model.decoder.embed_positions.weight", absolute=True),
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, shared: WhisperSharedPorts[Tensor]) -> Tensor:
        pos = reshape(DynamicSlice(self.seq, 0)(self.pos_embed.value(), shared.valid), (1, self.seq, self.d_model))
        return add(hidden, pos)


class WhisperDecoderModel(nn.Module):
    def __init__(
        self,
        cfg: WhisperCraftConfig,
        *,
        sequence_length: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
        qkvp_bits: int = 8,
        act_bits: int = 8,
    ) -> None:
        self.pos_embed = WhisperDecoderPosEmbed(cfg, sequence_length=sequence_length)
        self.layers = nn.ModuleList(
            [
                WhisperDecoderLayer(
                    cfg,
                    layer_idx=i,
                    sequence_length=sequence_length,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    qkvp_bits=qkvp_bits,
                    act_bits=act_bits,
                )
                for i in range(cfg.decoder_layers)
            ]
        )
        self.head = WhisperDecoderHead(cfg, sequence_length=sequence_length, head_bits=head_bits, act_bits=act_bits)

    @program
    def forward(
        self,
        hidden: Tensor,
        layer_ports: tuple[WhisperLayerPorts[Tensor], ...],
        shared: WhisperSharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden = self.pos_embed(hidden, shared)
        for layer, ports in zip(self.layers, layer_ports, strict=True):
            hidden = layer(hidden, ports, shared)
        return {"logits": self.head(hidden, shared)}


def build_whisper_decoder(
    cfg: WhisperCraftConfig,
    *,
    sequence_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
) -> ProgramDefinition:
    model = WhisperDecoderModel(
        cfg,
        sequence_length=sequence_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        qkvp_bits=8 if cache_hmfp else 16,
        act_bits=act_bits,
    )
    kv_spec = (1, cfg.decoder_attention_heads, cfg.cache_length, cfg.head_dim)
    cross_spec = tir.TensorSpec((1, cfg.decoder_attention_heads, cfg.encoder_positions, cfg.head_dim))
    layer_ports = tuple(
        WhisperLayerPorts(
            key=cp.key,
            value=cp.value,
            cross_key=cross_spec,
            cross_value=cross_spec,
        )
        for cp in (kv_cache_ports(kv_spec, cache_hmfp=cache_hmfp) for _ in range(cfg.decoder_layers))
    )
    shared = WhisperSharedPorts(
        valid=tir.TensorSpec((1,), "int32"),
        current=tir.TensorSpec((1,), "int32"),
        cross_mask=tir.TensorSpec((1, 1, 1, cfg.encoder_positions)),
    )
    return define(
        model,
        tir.TensorSpec((1, sequence_length, cfg.d_model)),
        layer_ports,
        shared,
    )


def build_whisper_decoder_spec(
    cfg: WhisperCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    sequence_length: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
    cache_hmfp: bool = True,
) -> CraftGraphSpec:
    definition = build_whisper_decoder(
        cfg,
        sequence_length=sequence_length,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        act_bits=act_bits,
        cache_hmfp=cache_hmfp,
    )
    return CraftGraphSpec(
        component="decoder",
        bucket=bucket,
        name=graph_name,
        weight_group="decoder",
        program=definition.program,
        registry=definition.weight_registry,
        compile_options=default_llm_build_options(
            num_layers=cfg.decoder_layers,
            flash_attention=2,
        ),
    )
