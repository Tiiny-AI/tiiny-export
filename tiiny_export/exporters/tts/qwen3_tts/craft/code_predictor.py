"""Craft merged 15-step autoregressive codec_predictor graph for Qwen3-TTS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    argmax,
    concat,
    group_matmul,
    mul,
    nn,
    reduce_sum,
    reshape,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .config import Qwen3TTSCodePredictorCraftConfig
from .talker import Qwen3SwiGLUMLP, qwen3_linear


@dataclass(frozen=True)
class _CodePredictorRopeSlice:
    """Rank-4 FP16 RoPE slice ``[1, 1, seq_len, head_dim]`` at fixed ``offset``."""

    offset: int
    seq_len: int
    head_dim: int
    rope_theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        phase = np.outer(np.arange(self.offset, self.offset + self.seq_len, dtype=np.float32), inv_freq)
        angles = np.concatenate((phase, phase), axis=-1)
        table = (np.sin(angles) if self.sine else np.cos(angles)).astype(np.float16)
        return np.ascontiguousarray(table.reshape(1, 1, self.seq_len, self.head_dim))


@dataclass(frozen=True)
class _Causal2Mask:
    """Upper-triangular additive mask ``[[[[0, -65504], [0, 0]]]]`` in FP16."""

    def build(self) -> np.ndarray:
        return np.array([[[[0.0, -65504.0], [0.0, 0.0]]]], dtype=np.float16)


_CP_RESIDUAL_SCALE = 1.0 / 16.0


class CodePredictorEntry(nn.Model):
    """Project talker embeddings (when needed) and keep initial frame_0 acoustic embedding."""

    def __init__(self, cfg: Qwen3TTSCodePredictorCraftConfig, *, head_bits: int) -> None:
        self.has_projection = cfg.has_projection
        if self.has_projection:
            self.small_to_mtp_projection = qwen3_linear(
                cfg.talker_hidden_size, cfg.hidden_size, bias=True, bits=head_bits
            )
            self.set_checkpoint_bindings(
                {
                    "small_to_mtp_projection.weight": CheckpointBinding(
                        "talker.code_predictor.small_to_mtp_projection.weight", absolute=True
                    ),
                    "small_to_mtp_projection.bias": CheckpointBinding(
                        "talker.code_predictor.small_to_mtp_projection.bias", absolute=True
                    ),
                }
            )

    def forward(self, inputs_embeds: Tensor) -> tuple[Tensor, Tensor]:
        frame0_embed = Slice(1, 1, 2)(inputs_embeds)
        hidden = self.small_to_mtp_projection(inputs_embeds) if self.has_projection else inputs_embeds
        return mul(hidden, _CP_RESIDUAL_SCALE), frame0_embed


class CodePredictorFeedback(nn.Model):
    """Predict a code and project its embedding for the next step."""

    def __init__(self, cfg: Qwen3TTSCodePredictorCraftConfig, *, step_idx: int, head_bits: int) -> None:
        self.has_projection = cfg.has_projection
        self.head = CodePredictorStepHead(cfg, step_idx=step_idx, head_bits=head_bits)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.talker_hidden_size)
        bindings = {
            "embed.weight": CheckpointBinding(
                f"talker.code_predictor.model.codec_embedding.{step_idx}.weight", absolute=True
            )
        }
        if self.has_projection:
            self.small_to_mtp_projection = qwen3_linear(
                cfg.talker_hidden_size, cfg.hidden_size, bias=True, bits=head_bits
            )
            bindings["small_to_mtp_projection.weight"] = CheckpointBinding(
                "talker.code_predictor.small_to_mtp_projection.weight", absolute=True
            )
            bindings["small_to_mtp_projection.bias"] = CheckpointBinding(
                "talker.code_predictor.small_to_mtp_projection.bias", absolute=True
            )
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = self.head.forward(hidden)
        token_id = argmax(logits, dim=-1, keepdim=False)
        tok_embed = self.embed(token_id)
        hidden = self.small_to_mtp_projection(tok_embed) if self.has_projection else tok_embed
        return mul(hidden, _CP_RESIDUAL_SCALE), token_id, tok_embed


class _CodePredictorLayer(nn.Model):
    """The two-token prefill and single-token predictions share the same checkpoint projections."""

    def __init__(
        self,
        cfg: Qwen3TTSCodePredictorCraftConfig,
        *,
        layer_idx: int,
        pos_offset: int,
        tokens: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        self.tokens = tokens
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        prefix = f"talker.code_predictor.model.layers.{layer_idx}"
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        bias = cfg.attention_bias

        scaled_eps = cfg.rms_norm_eps * (_CP_RESIDUAL_SCALE**2)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        self.fused_qkv = attention_bits == 8
        if self.fused_qkv:
            self.qkv_proj = qwen3_linear(cfg.hidden_size, q_dim + 2 * kv_dim, bias=bias, bits=attention_bits)
        else:
            self.q_proj = qwen3_linear(cfg.hidden_size, q_dim, bias=bias, bits=attention_bits)
            self.k_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
            self.v_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
        self.o_proj = qwen3_linear(q_dim, cfg.hidden_size, bias=bias, bits=attention_bits)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = RoPE()
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=scaled_eps)
        self.mlp = Qwen3SwiGLUMLP(
            cfg.hidden_size,
            cfg.intermediate_size,
            ffn_bits=ffn_bits,
            up_scale=_CP_RESIDUAL_SCALE,
        )

        self.cos = DerivedConstant(
            f"qwen3_tts.pred.cos.p{pos_offset}.s{tokens}.d{self.head_dim}.t{cfg.rope_theta}",
            (1, 1, tokens, self.head_dim),
            "float16",
            _CodePredictorRopeSlice(pos_offset, tokens, self.head_dim, cfg.rope_theta, False),
        )
        self.sin = DerivedConstant(
            f"qwen3_tts.pred.sin.p{pos_offset}.s{tokens}.d{self.head_dim}.t{cfg.rope_theta}",
            (1, 1, tokens, self.head_dim),
            "float16",
            _CodePredictorRopeSlice(pos_offset, tokens, self.head_dim, cfg.rope_theta, True),
        )
        if tokens == 2:
            self.mask = DerivedConstant("qwen3_tts.pred.causal_mask_2", (1, 1, 2, 2), "float16", _Causal2Mask())

        bindings = {
            "input_layernorm.weight": CheckpointBinding(f"{prefix}.input_layernorm.weight", absolute=True),
            "o_proj.weight": CheckpointBinding(f"{prefix}.self_attn.o_proj.weight", absolute=True),
            "q_norm.weight": CheckpointBinding(f"{prefix}.self_attn.q_norm.weight", absolute=True),
            "k_norm.weight": CheckpointBinding(f"{prefix}.self_attn.k_norm.weight", absolute=True),
            "post_attention_layernorm.weight": CheckpointBinding(
                f"{prefix}.post_attention_layernorm.weight", absolute=True
            ),
            "mlp.gate_proj.weight": CheckpointBinding(f"{prefix}.mlp.gate_proj.weight", absolute=True),
            "mlp.up_proj.weight": CheckpointBinding(f"{prefix}.mlp.up_proj.weight", absolute=True),
            "mlp.down_proj.weight": CheckpointBinding(f"{prefix}.mlp.down_proj.weight", absolute=True),
        }
        for field in ("weight", "bias") if bias else ("weight",):
            projections = tuple(f"{prefix}.self_attn.{key}_proj.{field}" for key in ("q", "k", "v"))
            if self.fused_qkv:
                bindings[f"qkv_proj.{field}"] = CheckpointBinding(
                    projections, (TensorTransform("concat", (0,)),), absolute=True
                )
            else:
                for key, source in zip(("q", "k", "v"), projections, strict=True):
                    bindings[f"{key}_proj.{field}"] = CheckpointBinding(source, absolute=True)
        if bias:
            bindings["o_proj.bias"] = CheckpointBinding(f"{prefix}.self_attn.o_proj.bias", absolute=True)
        self.set_checkpoint_bindings(bindings)

    def _project_qkv(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        normed = self.input_layernorm(hidden)
        heads, kv = self.num_heads, self.num_kv_heads
        if self.fused_qkv:
            packed = reshape(self.qkv_proj(normed), (1, self.tokens, heads + 2 * kv, self.head_dim))
            q = transpose(self.q_norm(Slice(2, 0, heads)(packed)), (0, 2, 1, 3))
            k = transpose(self.k_norm(Slice(2, heads, heads + kv)(packed)), (0, 2, 1, 3))
            v = transpose(Slice(2, heads + kv, heads + 2 * kv)(packed), (0, 2, 1, 3))
            # Q and K use the same position table. Keep the two RMSNorm weights independent.
            rotated = self.rope(concat((q, k), dim=1), self.cos.value(), self.sin.value())
            return Slice(1, 0, heads)(rotated), Slice(1, heads, heads + kv)(rotated), v

        q = transpose(self.q_norm(reshape(self.q_proj(normed), (1, self.tokens, heads, self.head_dim))), (0, 2, 1, 3))
        k = transpose(self.k_norm(reshape(self.k_proj(normed), (1, self.tokens, kv, self.head_dim))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, self.tokens, kv, self.head_dim)), (0, 2, 1, 3))
        q = self.rope(q, self.cos.value(), self.sin.value())
        k = self.rope(k, self.cos.value(), self.sin.value())
        return q, k, v


class CodePredictorLayerPrefill(_CodePredictorLayer):
    """Process the first two tokens with a causal mask."""

    def __init__(
        self,
        cfg: Qwen3TTSCodePredictorCraftConfig,
        *,
        layer_idx: int,
        attention_bits: int,
        ffn_bits: int,
        last_layer: bool,
    ) -> None:
        super().__init__(
            cfg, layer_idx=layer_idx, pos_offset=0, tokens=2, attention_bits=attention_bits, ffn_bits=ffn_bits
        )
        self.last_layer = last_layer

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = self._project_qkv(hidden)
        scores = add(group_matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)), self.groups), self.mask.value())
        attended = group_matmul(softmax(scores, dim=-1), v, self.groups)
        attn_out = self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, 2, self.num_heads * self.head_dim)))

        h = add(hidden, mul(attn_out, _CP_RESIDUAL_SCALE))
        if self.last_layer:
            h = Slice(1, 1, 2)(h)
        h = add(h, self.mlp.forward(self.post_attention_layernorm(h)))
        return h, k, v


class CodePredictorLayerStep(_CodePredictorLayer):
    """Single-token autoregressive layer at position ``pos_offset = step_idx + 1``."""

    def __init__(
        self,
        cfg: Qwen3TTSCodePredictorCraftConfig,
        *,
        layer_idx: int,
        pos_offset: int,
        attention_bits: int,
        ffn_bits: int,
    ) -> None:
        super().__init__(
            cfg, layer_idx=layer_idx, pos_offset=pos_offset, tokens=1, attention_bits=attention_bits, ffn_bits=ffn_bits
        )

    def forward(self, hidden: Tensor, past_k: Tensor, past_v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = self._project_qkv(hidden)
        new_k = concat((past_k, k), dim=2)
        new_v = concat((past_v, v), dim=2)
        scores = group_matmul(mul(q, self.scale), transpose(new_k, (0, 1, 3, 2)), self.groups)
        attended = group_matmul(softmax(scores, dim=-1), new_v, self.groups)
        attn_out = self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, 1, self.num_heads * self.head_dim)))

        h = add(hidden, mul(attn_out, _CP_RESIDUAL_SCALE))
        h = add(h, self.mlp.forward(self.post_attention_layernorm(h)))
        return h, new_k, new_v


class CodePredictorStepHead(nn.Model):
    """Shared final RMSNorm + per-step ``lm_head.{step_idx}``."""

    def __init__(self, cfg: Qwen3TTSCodePredictorCraftConfig, *, step_idx: int, head_bits: int) -> None:
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps * (_CP_RESIDUAL_SCALE**2))
        self.lm_head = qwen3_linear(cfg.hidden_size, cfg.vocab_size, bias=False, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("talker.code_predictor.model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(f"talker.code_predictor.lm_head.{step_idx}.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.lm_head(self.norm(hidden))


class CodePredictorPrefill(nn.Model):
    """Run both initial positions, then predict the first code and initialize feedback."""

    def __init__(
        self, cfg: Qwen3TTSCodePredictorCraftConfig, *, attention_bits: int, ffn_bits: int, head_bits: int
    ) -> None:
        self.entry = CodePredictorEntry(cfg, head_bits=head_bits)
        self.layers = nn.ModuleList(
            CodePredictorLayerPrefill(
                cfg,
                layer_idx=i,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                last_layer=i + 1 == cfg.num_hidden_layers,
            )
            for i in range(cfg.num_hidden_layers)
        )
        self.first = CodePredictorFeedback(cfg, step_idx=0, head_bits=head_bits)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        hidden, frame0 = self.entry.forward(inputs)
        keys, values = [], []
        for layer in self.layers:
            hidden, key, value = layer.forward(hidden)
            keys.append(key)
            values.append(value)
        x, token, embedding = self.first.forward(hidden)
        return x, concat(tuple(keys), dim=0), concat(tuple(values), dim=0), token, concat((frame0, embedding), dim=1)


class CodePredictorDecode(nn.Model):
    """Run all layers for one code with K/V stacked on the leading layer axis."""

    def __init__(
        self,
        cfg: Qwen3TTSCodePredictorCraftConfig,
        *,
        step_idx: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
    ) -> None:
        self.layers = nn.ModuleList(
            CodePredictorLayerStep(
                cfg, layer_idx=i, pos_offset=step_idx + 1, attention_bits=attention_bits, ffn_bits=ffn_bits
            )
            for i in range(cfg.num_hidden_layers)
        )
        if step_idx + 1 == cfg.num_steps:
            self.head = CodePredictorStepHead(cfg, step_idx=step_idx, head_bits=head_bits)
        else:
            self.feedback = CodePredictorFeedback(cfg, step_idx=step_idx, head_bits=head_bits)

    def forward(
        self, hidden: Tensor, prev_k: Tensor, prev_v: Tensor, ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        keys, values = [], []
        for i, layer in enumerate(self.layers):
            hidden, key, value = layer.forward(hidden, Slice(0, i, i + 1)(prev_k), Slice(0, i, i + 1)(prev_v))
            keys.append(key)
            values.append(value)
        x, token, embedding = self.feedback.forward(hidden)
        return x, concat(tuple(keys), dim=0), concat(tuple(values), dim=0), concat((ids, token), dim=1), embedding


class CodePredictorFinal(CodePredictorDecode):
    """Return final logits for the host and sum preceding embeddings in the original order."""

    def forward(self, hidden: Tensor, prev_k: Tensor, prev_v: Tensor, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        for i, layer in enumerate(self.layers):
            hidden, _, _ = layer.forward(hidden, Slice(0, i, i + 1)(prev_k), Slice(0, i, i + 1)(prev_v))
        return self.head.forward(hidden), reduce_sum(embeddings, dim=1, keepdim=True)


def build_qwen3_tts_code_predictor(
    cfg: Qwen3TTSCodePredictorCraftConfig,
    *,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    graph_name: str = "qwen3_tts_codec_predictor",
) -> ComponentGraph:
    """Build merged ``num_code_groups - 1`` autoregressive Craft graph for ``codec_predictor``."""
    num_steps = cfg.num_steps
    if num_steps < 2:
        raise ValueError("codec_predictor needs at least one feedback code and one final logit step")
    inputs = {"inputs_embeds": tir.TensorSpec((1, 2, cfg.talker_hidden_size))}
    outputs = {
        "logits": tir.TensorSpec((1, 1, cfg.vocab_size)),
        "codec_ids": tir.TensorSpec((1, num_steps - 1), "int32"),
        "codec_sum": tir.TensorSpec((1, 1, cfg.talker_hidden_size)),
    }

    builder = GraphBuilder(head_bits)
    graph = tir.GraphBuilder(inputs)
    (inputs_embeds,) = graph.inputs

    # Write each embedding once. An incremental sum here changes FP16 rounding across the frame.
    embeddings = graph.buffer(tir.TensorSpec((1, num_steps, cfg.talker_hidden_size)))
    prefill = builder.stage(
        CodePredictorPrefill(cfg, attention_bits=attention_bits, ffn_bits=ffn_bits, head_bits=head_bits),
        prefix="prefill",
    )
    first = graph.view(embeddings, (1, 2, cfg.talker_hidden_size), axis=1)
    h, k, v, codec_ids, _ = graph.call(prefill, inputs_embeds, outputs=("hidden", "key", "value", "ids", first))
    for i in range(1, num_steps - 1):
        stage = builder.stage(
            CodePredictorDecode(cfg, step_idx=i, attention_bits=attention_bits, ffn_bits=ffn_bits, head_bits=head_bits),
            prefix=f"step.{i}",
        )
        row = graph.view(embeddings, (1, 1, cfg.talker_hidden_size), axis=1, offset=i + 1)
        ports = (f"h_{i}", f"k_{i}", f"v_{i}", f"ids_{i}", row)
        h, k, v, codec_ids, _ = graph.call(stage, h, k, v, codec_ids, outputs=ports)
    last = builder.stage(
        CodePredictorFinal(
            cfg, step_idx=num_steps - 1, attention_bits=attention_bits, ffn_bits=ffn_bits, head_bits=head_bits
        ),
        prefix="final",
    )
    all_rows = graph.view(embeddings, (1, num_steps, cfg.talker_hidden_size), axis=1)
    logits, codec_sum = graph.call(last, h, k, v, all_rows, outputs=2)
    return builder.finish(
        graph_name,
        "codec_predictor",
        graph.build({"logits": logits, "codec_ids": codec_ids, "codec_sum": codec_sum}),
        inputs,
        outputs,
    )
