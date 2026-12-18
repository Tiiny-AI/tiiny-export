"""Craft builder for Nemotron-3.5-Transcribe 30B-A4B hybrid Mamba-2/MoE/Attention LLM + fused MTP."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Generic, TypeVar

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    FlashAttention,
    Mamba2ChunkScan,
    Mamba2RecurrentScan,
    QuantizationPolicy,
    Slice,
    SSFPLinear,
    SSFPLinearWeights,
    Tensor,
    TensorTransform,
    TopK,
    WeightQuantization,
    add,
    argmax,
    concat,
    constant,
    exp,
    gather,
    mul,
    nn,
    quantize_ssfp_linear,
    relu,
    repeat_interleave,
    reshape,
    sigmoid,
    silu,
    softplus,
    sub,
    transpose,
)
from tiiny_craft.ops import RMSNorm as RMSNormOp
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_llm_build_options,
)

from ..metadata import mtp_graph_names


@dataclass(frozen=True)
class Ones:
    size: int

    def build(self) -> np.ndarray:
        return np.ones((self.size,), np.float16)


@dataclass(frozen=True)
class Triangle:
    size: int = 64

    def build(self) -> np.ndarray:
        return np.tril(np.ones((self.size, self.size), np.float16))


@dataclass(frozen=True)
class CumulativeOperand:
    bits: int
    part: str

    def build(self) -> np.ndarray:
        payload = quantize_ssfp_linear(np.tril(np.ones((64, 64), np.float16)), bits=self.bits)
        return getattr(payload, self.part)


def _precision(bits: int, act_bits: int = 8) -> QuantizationPolicy:
    return QuantizationPolicy(weights=WeightQuantization(bits), activations=ActivationQuantization(bits=act_bits))


T = TypeVar("T")


@dataclass(frozen=True)
class TranscribeMambaPorts(Generic[T]):
    conv_state: T
    ssm_state: T


@dataclass(frozen=True)
class TranscribeAttentionPorts(Generic[T]):
    past_key_cache: T
    past_value_cache: T


class _TranscribeDepthwiseConv(nn.Module):
    """4-tap causal depthwise conv over (1, C, 3 + S) history -> (1, C, S)."""

    def __init__(self, channels: int, sequence_length: int) -> None:
        self.channels = int(channels)
        self.sequence_length = int(sequence_length)
        self.weight = nn.Parameter((self.channels, 1, 4))
        self.bias = nn.Parameter((self.channels,))

    def forward(self, history: Tensor) -> Tensor:
        w = constant(self.weight.value())
        out = mul(
            Slice(2, 0, self.sequence_length)(history),
            reshape(Slice(2, 0, 1)(w), (1, self.channels, 1)),
        )
        for tap in range(1, 4):
            out = add(
                out,
                mul(
                    Slice(2, tap, tap + self.sequence_length)(history),
                    reshape(Slice(2, tap, tap + 1)(w), (1, self.channels, 1)),
                ),
            )
        out = add(out, reshape(constant(self.bias.value()), (1, self.channels, 1)))
        return silu(out)


class _TranscribeGatedNorm(nn.Module):
    def __init__(self, heads: int, head_dim: int, groups: int, eps: float, sequence_length: int) -> None:
        self.width = heads * head_dim
        self.groups = groups
        self.group_width = self.width // groups
        self.sequence_length = sequence_length
        self.operator = RMSNormOp(self.group_width, eps=eps)
        self.unit_weight = DerivedConstant(
            f"nemotron.mamba.norm_ones.{self.group_width}", (self.group_width,), "float16", Ones(self.group_width)
        )
        self.weight = nn.Parameter((self.width,))

    def forward(self, value: Tensor, gate: Tensor) -> Tensor:
        gated = mul(value, silu(gate))
        grouped = reshape(gated, (1, self.sequence_length, self.groups, self.group_width))
        normed = reshape(
            self.operator(grouped, self.unit_weight.value()),
            (1, self.sequence_length, self.width),
        )
        return mul(normed, constant(self.weight.value()))


class TranscribeMambaLayer(nn.Model):
    """Nemotron-3.5-Transcribe Mamba-2 layer with single (1, 3, 6144) conv_state ABI."""

    def __init__(self, metadata: dict[str, Any], *, sequence_length: int, bits: int, act_bits: int = 8) -> None:
        self.metadata = metadata
        self.sequence_length = int(sequence_length)
        self.hidden = int(metadata["hidden_size"])
        self.heads = int(metadata["mamba_heads"])
        self.groups = int(metadata["mamba_groups"])
        self.head_dim = int(metadata["head_dim"])
        self.state_dim = int(metadata["state_dim"])
        self.width = self.heads * self.head_dim  # 4096
        self.bc_width = 2 * self.groups * self.state_dim  # 2048
        self.conv_channels = self.width + self.bc_width  # 6144

        pol = _precision(bits, act_bits)
        self.norm = nn.RMSNorm(self.hidden, eps=float(metadata["epsilon"]))
        self.gate_proj = nn.Linear(self.hidden, self.width, precision=pol, bias=False)
        self.raw_proj = nn.Linear(self.hidden, self.conv_channels, precision=pol, bias=False)
        self.dt_proj = nn.Linear(self.hidden, self.heads, precision=pol, bias=False)
        self.out_proj = nn.Linear(self.width, self.hidden, precision=pol, bias=False)
        self.conv = _TranscribeDepthwiseConv(self.conv_channels, self.sequence_length)
        self.gated_norm = _TranscribeGatedNorm(
            self.heads, self.head_dim, self.groups, float(metadata["epsilon"]), self.sequence_length
        )
        self.A = nn.Parameter(
            (self.heads,),
            binding=CheckpointBinding(
                "mixer._fp32_params.A_log",
                (TensorTransform.exp(), TensorTransform.scale(-1.0)),
            ),
        )
        self.D = nn.Parameter((self.heads,), binding=CheckpointBinding("mixer._fp32_params.D"))
        self.dt_bias = nn.Parameter((self.heads,), binding=CheckpointBinding("mixer._fp32_params.dt_bias"))

        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm.weight"),
                "gate_proj.weight": CheckpointBinding(
                    "mixer.in_proj.weight",
                    (TensorTransform.narrow(axis=0, start=0, length=self.width),),
                ),
                "raw_proj.weight": CheckpointBinding(
                    "mixer.in_proj.weight",
                    (TensorTransform.narrow(axis=0, start=self.width, length=self.conv_channels),),
                ),
                "dt_proj.weight": CheckpointBinding(
                    "mixer.in_proj.weight",
                    (TensorTransform.narrow(axis=0, start=self.width + self.conv_channels, length=self.heads),),
                ),
                "out_proj.weight": CheckpointBinding("mixer.out_proj.weight"),
                "conv.weight": CheckpointBinding("mixer.conv1d.weight"),
                "conv.bias": CheckpointBinding("mixer.conv1d.bias"),
                "gated_norm.weight": CheckpointBinding("mixer.norm.weight"),
            }
        )

        if self.sequence_length == 2:
            self.scan = Mamba2RecurrentScan()
        else:
            self.conv_tail = DynamicSlice(3, 2)
            self.scan = Mamba2ChunkScan(self.sequence_length // 64, self.heads, self.state_dim, self.head_dim)
            self.cumsum = SSFPLinear(64, 64, bits=bits)
            self.cumsum_mantissa = DerivedConstant(
                f"nemotron.mamba.cumsum{bits}.mantissa", (1, 64, 64), "int8", CumulativeOperand(bits, "mantissa")
            )
            self.cumsum_scale = DerivedConstant(
                f"nemotron.mamba.cumsum{bits}.scale", (1, 1, 64), "float16", CumulativeOperand(bits, "scale")
            )
            self.triangle = DerivedConstant("nemotron.mamba.triangle", (64, 64), "float16", Triangle())

    def forward(
        self, hidden: Tensor, mask: Tensor, current: Tensor, ports: TranscribeMambaPorts[Tensor]
    ) -> tuple[Tensor, Tensor]:
        seq = self.sequence_length
        normed = self.norm(hidden)
        gate = self.gate_proj(normed)
        raw = transpose(self.raw_proj(normed), (0, 2, 1))
        conv_in = transpose(ports.conv_state, (0, 2, 1))
        history = concat((conv_in, raw), 2)
        next_conv = transpose(self.conv_tail(history, current), (0, 2, 1))
        convolved = transpose(self.conv(history), (0, 2, 1))

        grouped = self.groups * self.state_dim
        x = reshape(Slice(2, 0, self.width)(convolved), (1, seq, self.heads, self.head_dim))
        key = reshape(Slice(2, self.width, self.width + grouped)(convolved), (1, seq, self.groups, self.state_dim))
        query = reshape(
            Slice(2, self.width + grouped, self.conv_channels)(convolved), (1, seq, self.groups, self.state_dim)
        )
        key = repeat_interleave(key, self.heads // self.groups, dim=2)
        query = repeat_interleave(query, self.heads // self.groups, dim=2)

        dt = mul(
            softplus(add(self.dt_proj(normed), constant(self.dt_bias.value()))),
            reshape(mask, (1, seq, 1)),
        )
        decay = mul(dt, reshape(constant(self.A.value()), (1, 1, self.heads)))
        value = mul(x, reshape(dt, (1, seq, self.heads, 1)))
        query, key, value = (transpose(t, (0, 2, 1, 3)) for t in (query, key, value))
        decay = transpose(decay, (0, 2, 1))

        chunks = seq // 64
        query, key = (reshape(t, (1, self.heads, chunks, 64, self.state_dim)) for t in (query, key))
        value = reshape(value, (1, self.heads, chunks, 64, self.head_dim))
        cumulative = self.cumsum(
            reshape(decay, (1, self.heads, chunks, 64)),
            SSFPLinearWeights(self.cumsum_mantissa.value(), self.cumsum_scale.value()),
        )
        triangle = self.triangle.value()
        delta = sub(
            reshape(cumulative, (1, self.heads, chunks, 64, 1)),
            reshape(cumulative, (1, self.heads, chunks, 1, 64)),
        )
        decay_mask = mul(exp(mul(delta, triangle)), triangle)
        core = self.scan(query, key, value, decay_mask, triangle, cumulative, ports.ssm_state)
        core = transpose(reshape(core, (1, self.heads, seq, self.head_dim)), (0, 2, 1, 3))
        core = add(core, mul(x, reshape(constant(self.D.value()), (1, 1, self.heads, 1))))
        out = self.out_proj(self.gated_norm(reshape(core, (1, seq, self.width)), gate))
        return add(hidden, out), next_conv


class TranscribeVerifyMambaLayer(TranscribeMambaLayer):
    """2-step Mamba-2 verification with explicit (conv_1, ssm_1, conv_2, ssm_2) checkpoints."""

    def forward(
        self, hidden: Tensor, ports: TranscribeMambaPorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        normed = self.norm(hidden)
        gate = self.gate_proj(normed)
        raw = transpose(self.raw_proj(normed), (0, 2, 1))
        conv_in = transpose(ports.conv_state, (0, 2, 1))
        history = concat((conv_in, raw), 2)  # (1, 6144, 5)
        conv_1 = transpose(Slice(2, 1, 4)(history), (0, 2, 1))
        conv_2 = transpose(Slice(2, 2, 5)(history), (0, 2, 1))
        convolved = transpose(self.conv(history), (0, 2, 1))

        grouped = self.groups * self.state_dim
        x = reshape(Slice(2, 0, self.width)(convolved), (1, 2, self.heads, self.head_dim))
        key = reshape(Slice(2, self.width, self.width + grouped)(convolved), (1, 2, self.groups, self.state_dim))
        query = reshape(
            Slice(2, self.width + grouped, self.conv_channels)(convolved), (1, 2, self.groups, self.state_dim)
        )
        key = repeat_interleave(key, self.heads // self.groups, dim=2)
        query = repeat_interleave(query, self.heads // self.groups, dim=2)

        dt = softplus(add(self.dt_proj(normed), constant(self.dt_bias.value())))
        decay = transpose(mul(dt, reshape(constant(self.A.value()), (1, 1, self.heads))), (0, 2, 1))
        value = transpose(mul(x, reshape(dt, (1, 2, self.heads, 1))), (0, 2, 1, 3))
        query, key = (transpose(t, (0, 2, 1, 3)) for t in (query, key))

        y1, ssm_1 = self.scan(
            Slice(2, 0, 1)(query),
            Slice(2, 0, 1)(key),
            Slice(2, 0, 1)(value),
            Slice(2, 0, 1)(decay),
            ports.ssm_state,
        )
        y2, ssm_2 = self.scan(
            Slice(2, 1, 2)(query),
            Slice(2, 1, 2)(key),
            Slice(2, 1, 2)(value),
            Slice(2, 1, 2)(decay),
            ssm_1,
        )
        core = transpose(concat((y1, y2), 2), (0, 2, 1, 3))
        core = add(core, mul(x, reshape(constant(self.D.value()), (1, 1, self.heads, 1))))
        out = self.out_proj(self.gated_norm(reshape(core, (1, 2, self.width)), gate))
        return add(hidden, out), conv_1, ssm_1, conv_2, ssm_2


class TranscribeAttentionLayer(nn.Model):
    def __init__(self, metadata: dict[str, Any], *, sequence_length: int, bits: int, act_bits: int = 8) -> None:
        self.sequence_length = int(sequence_length)
        self.hidden = int(metadata["hidden_size"])
        self.heads = int(metadata["attention_heads"])
        self.kv_heads = int(metadata["kv_heads"])
        self.head_dim = int(metadata["attention_head_dim"])

        pol = _precision(bits, act_bits)
        self.norm = nn.RMSNorm(self.hidden, eps=float(metadata["epsilon"]))
        self.q_proj = nn.Linear(self.hidden, self.heads * self.head_dim, precision=pol, bias=False)
        self.k_proj = nn.Linear(self.hidden, self.kv_heads * self.head_dim, precision=pol, bias=False)
        self.v_proj = nn.Linear(self.hidden, self.kv_heads * self.head_dim, precision=pol, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, self.hidden, precision=pol, bias=False)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads, num_kv_heads=self.kv_heads, is_causal=True, q_bits=8, k_bits=8, v_bits=8, p_bits=8
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm.weight"),
                "q_proj.weight": CheckpointBinding("mixer.q_proj.weight"),
                "k_proj.weight": CheckpointBinding("mixer.k_proj.weight"),
                "v_proj.weight": CheckpointBinding("mixer.v_proj.weight"),
                "o_proj.weight": CheckpointBinding("mixer.o_proj.weight"),
            }
        )

    def forward(self, hidden: Tensor, past: Tensor, current: Tensor, ports: TranscribeAttentionPorts[Tensor]) -> Tensor:
        normed = self.norm(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.sequence_length, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(
            reshape(self.k_proj(normed), (1, self.sequence_length, self.kv_heads, self.head_dim)), (0, 2, 1, 3)
        )
        v = transpose(
            reshape(self.v_proj(normed), (1, self.sequence_length, self.kv_heads, self.head_dim)), (0, 2, 1, 3)
        )
        k = self.cache(k, ports.past_key_cache, valid_length=past, current_length=current)
        v = self.cache(v, ports.past_value_cache, valid_length=past, current_length=current)
        out = self.attention(q, k, v, past_seq_length=past, current_input_length=current)
        out = self.o_proj(reshape(transpose(out, (0, 2, 1, 3)), (1, self.sequence_length, self.heads * self.head_dim)))
        return add(hidden, out)


class TranscribeMoELayer(nn.Model):
    def __init__(self, metadata: dict[str, Any], *, moe_bits: int, shared_bits: int, act_bits: int = 8) -> None:
        self.hidden = int(metadata["hidden_size"])
        self.inter = int(metadata["intermediate_size"])
        self.shared_inter = int(metadata["shared_intermediate_size"])
        self.num_experts = int(metadata["num_experts"])
        self.top_k = int(metadata["top_k"])
        self.routed_scale = float(metadata["routed_scale"])

        self.norm = nn.RMSNorm(self.hidden, eps=float(metadata["epsilon"]))
        self.gate = nn.Linear(self.hidden, self.num_experts, bias=False, precision=None)
        self.correction = nn.Parameter(
            (self.num_experts,), binding=CheckpointBinding("mixer.gate.e_score_correction_bias")
        )
        self.topk = TopK(self.top_k)
        self.experts = nn.MoE(
            self.hidden,
            self.inter,
            self.num_experts,
            self.top_k,
            gated=False,
            bias=False,
            bits=moe_bits,
            activation_type="relu2",
            normalize_routing_weights=True,
            topk_outside=True,
        )
        shared_pol = _precision(shared_bits, act_bits)
        self.shared_up = nn.Linear(self.hidden, self.shared_inter, precision=shared_pol, bias=False)
        self.shared_down = nn.Linear(self.shared_inter, self.hidden, precision=shared_pol, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm.weight"),
                "gate.weight": CheckpointBinding("mixer.gate.weight"),
                "experts.up.weight": CheckpointBinding(
                    "mixer.experts.gate_and_up_projs",
                    (TensorTransform("transpose", (0, 2, 1)),),
                ),
                "experts.down.weight": CheckpointBinding(
                    "mixer.experts.down_projs",
                    (TensorTransform("transpose", (0, 2, 1)),),
                ),
                "shared_up.weight": CheckpointBinding("mixer.shared_experts.up_proj.weight"),
                "shared_down.weight": CheckpointBinding("mixer.shared_experts.down_proj.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        x = self.norm(hidden)
        scores = sigmoid(self.gate(x))
        _, selected = self.topk(add(scores, constant(self.correction.value())))
        routed = self.experts(x, scores, selected_experts=selected)
        s = relu(self.shared_up(x))
        shared = self.shared_down(mul(s, s))
        return add(add(hidden, mul(routed, self.routed_scale)), shared)


class TranscribeMTPTeacherAttention(nn.Model):
    """MTP layer 0: enorm(embed) || hnorm(prev_hidden) -> eh_proj -> Attention."""

    def __init__(self, metadata: dict[str, Any], *, sequence_length: int, bits: int, act_bits: int = 8) -> None:
        self.sequence_length = int(sequence_length)
        self.hidden = int(metadata["hidden_size"])
        self.heads = int(metadata["attention_heads"])
        self.kv_heads = int(metadata["kv_heads"])
        self.head_dim = int(metadata["attention_head_dim"])
        eps = float(metadata["epsilon"])

        pol = _precision(bits, act_bits)
        self.enorm = nn.RMSNorm(self.hidden, eps=eps)
        self.hnorm = nn.RMSNorm(self.hidden, eps=eps)
        self.eh_proj = nn.Linear(2 * self.hidden, self.hidden, precision=pol, bias=False)
        self.norm = nn.RMSNorm(self.hidden, eps=eps)
        self.q_proj = nn.Linear(self.hidden, self.heads * self.head_dim, precision=pol, bias=False)
        self.k_proj = nn.Linear(self.hidden, self.kv_heads * self.head_dim, precision=pol, bias=False)
        self.v_proj = nn.Linear(self.hidden, self.kv_heads * self.head_dim, precision=pol, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, self.hidden, precision=pol, bias=False)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads, num_kv_heads=self.kv_heads, is_causal=True, q_bits=8, k_bits=8, v_bits=8, p_bits=8
        )
        p = "llm.mtp.layers.0"
        self.set_checkpoint_bindings(
            {
                "enorm.weight": CheckpointBinding(f"{p}.enorm.weight", absolute=True),
                "hnorm.weight": CheckpointBinding(f"{p}.hnorm.weight", absolute=True),
                "eh_proj.weight": CheckpointBinding(f"{p}.eh_proj.weight", absolute=True),
                "norm.weight": CheckpointBinding(f"{p}.norm.weight", absolute=True),
                "q_proj.weight": CheckpointBinding(f"{p}.mixer.q_proj.weight", absolute=True),
                "k_proj.weight": CheckpointBinding(f"{p}.mixer.k_proj.weight", absolute=True),
                "v_proj.weight": CheckpointBinding(f"{p}.mixer.v_proj.weight", absolute=True),
                "o_proj.weight": CheckpointBinding(f"{p}.mixer.o_proj.weight", absolute=True),
            }
        )

    def forward(
        self,
        embeddings: Tensor,
        previous_hidden: Tensor,
        past: Tensor,
        current: Tensor,
        ports: TranscribeAttentionPorts[Tensor],
    ) -> Tensor:
        hidden = self.eh_proj(concat((self.enorm(embeddings), self.hnorm(previous_hidden)), 2))
        normed = self.norm(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.sequence_length, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(
            reshape(self.k_proj(normed), (1, self.sequence_length, self.kv_heads, self.head_dim)), (0, 2, 1, 3)
        )
        v = transpose(
            reshape(self.v_proj(normed), (1, self.sequence_length, self.kv_heads, self.head_dim)), (0, 2, 1, 3)
        )
        k = self.cache(k, ports.past_key_cache, valid_length=past, current_length=current)
        v = self.cache(v, ports.past_value_cache, valid_length=past, current_length=current)
        out = self.attention(q, k, v, past_seq_length=past, current_input_length=current)
        out = self.o_proj(reshape(transpose(out, (0, 2, 1, 3)), (1, self.sequence_length, self.heads * self.head_dim)))
        return add(hidden, out)


class TranscribeMTPDraftStage(nn.Model):
    """MTP layer 1 final_norm + lm_head + argmax + embedding lookup + concat with inputs_embeds."""

    def __init__(self, metadata: dict[str, Any], *, head_bits: int, act_bits: int = 8) -> None:
        self.hidden = int(metadata["hidden_size"])
        self.vocab = int(metadata["vocab_size"])
        self.final_norm = nn.RMSNorm(self.hidden, eps=float(metadata["epsilon"]))
        self.lm_head = nn.Linear(self.hidden, self.vocab, precision=_precision(head_bits, act_bits), bias=False)
        self.embed = nn.Embedding(self.vocab, self.hidden)
        self.set_checkpoint_bindings(
            {
                "final_norm.weight": CheckpointBinding("llm.mtp.layers.1.final_layernorm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("llm.lm_head.weight", absolute=True),
                "embed.weight": CheckpointBinding("llm.model.embed_tokens.weight", absolute=True),
            }
        )

    def forward(self, mtp_hidden: Tensor, mtp_current: Tensor, inputs_embeds: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.final_norm(mtp_hidden)
        last = gather(normed, sub(mtp_current, 1), dim=1)
        scores = self.lm_head(last)
        draft_id = argmax(scores, -1)  # (1, 1) int32
        draft_emb = self.embed(draft_id)  # (1, 1, hidden)
        return draft_id, concat((inputs_embeds, draft_emb), 1)


class TranscribePrefillHead(nn.Model):
    def __init__(self, metadata: dict[str, Any], *, head_bits: int, act_bits: int = 8) -> None:
        self.norm = nn.RMSNorm(int(metadata["hidden_size"]), eps=float(metadata["epsilon"]))
        self.lm_head = nn.Linear(
            int(metadata["hidden_size"]),
            int(metadata["vocab_size"]),
            precision=_precision(head_bits, act_bits),
            bias=False,
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("llm.model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("llm.lm_head.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        normed = self.norm(hidden)
        hidden_out = gather(normed, sub(current, 1), dim=1)
        logits = self.lm_head(hidden_out)
        return normed, hidden_out, logits


class TranscribeVerifyHead(nn.Model):
    def __init__(self, metadata: dict[str, Any], *, head_bits: int, act_bits: int = 8) -> None:
        self.norm = nn.RMSNorm(int(metadata["hidden_size"]), eps=float(metadata["epsilon"]))
        self.lm_head = nn.Linear(
            int(metadata["hidden_size"]),
            int(metadata["vocab_size"]),
            precision=_precision(head_bits, act_bits),
            bias=False,
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("llm.model.norm.weight", absolute=True),
                "lm_head.weight": CheckpointBinding("llm.lm_head.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        normed = self.norm(hidden)
        logits = self.lm_head(normed)
        return logits, Slice(1, 0, 1)(normed), Slice(1, 1, 2)(normed)


def build_nemotron_transcribe_llm_spec(
    metadata: dict[str, Any],
    *,
    sequence_length: int,
    context_length: int = 65536,
    graph_name: str,
    mamba_bits: int = 8,
    attn_bits: int = 8,
    moe_bits: int = 4,
    shared_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    pattern = metadata["pattern"]
    hidden = int(metadata["hidden_size"])
    kv_heads = int(metadata["kv_heads"])
    head_dim = int(metadata["attention_head_dim"])
    mamba_heads = int(metadata["mamba_heads"])
    state_dim = int(metadata["state_dim"])
    mamba_head_dim = int(metadata["head_dim"])
    conv_channels = int(metadata["conv_channels"])
    num_layers = len(pattern)

    mamba_ports = TranscribeMambaPorts(
        conv_state=tir.TensorSpec((1, 3, conv_channels)),
        ssm_state=tir.TensorSpec((1, mamba_heads, state_dim, mamba_head_dim)),
    )
    attn_ports = TranscribeAttentionPorts(
        past_key_cache=tir.TensorSpec((1, kv_heads, context_length, head_dim)),
        past_value_cache=tir.TensorSpec((1, kv_heads, context_length, head_dim)),
    )

    bindings = nn.ModelBindings()
    stages = []
    for index, kind in enumerate(pattern):
        if kind == "M":
            mod = (
                TranscribeVerifyMambaLayer(metadata, sequence_length=2, bits=mamba_bits, act_bits=act_bits)
                if sequence_length == 2
                else TranscribeMambaLayer(metadata, sequence_length=sequence_length, bits=mamba_bits, act_bits=act_bits)
            )
            stages.append(
                replace(
                    bindings.bind_model(
                        mod,
                        prefix="llm.model.layers",
                        logical_prefix="layers",
                        indices=(index,),
                        layer_ports=mamba_ports,
                    ),
                    name=str(index),
                )
            )
        elif kind == "*":
            mod = TranscribeAttentionLayer(metadata, sequence_length=sequence_length, bits=attn_bits, act_bits=act_bits)
            stages.append(
                replace(
                    bindings.bind_model(
                        mod,
                        prefix="llm.model.layers",
                        logical_prefix="layers",
                        indices=(index,),
                        layer_ports=attn_ports,
                    ),
                    name=str(index),
                )
            )
        else:
            mod = TranscribeMoELayer(metadata, moe_bits=moe_bits, shared_bits=shared_bits, act_bits=act_bits)
            stages.append(
                bindings.bind_model(mod, prefix="llm.model.layers", logical_prefix="layers", indices=(index,))
            )

    mtp_attn_stage = replace(
        bindings.bind_model(
            TranscribeMTPTeacherAttention(metadata, sequence_length=sequence_length, bits=attn_bits, act_bits=act_bits),
            logical_prefix="mtp_attn",
            layer_ports=attn_ports,
        ),
        name=str(num_layers),
    )

    if sequence_length == 2:
        mtp_moe_stage = bindings.bind_model(
            TranscribeMoELayer(metadata, moe_bits=moe_bits, shared_bits=shared_bits, act_bits=act_bits),
            prefix="llm.mtp.layers",
            logical_prefix="mtp_moe",
            indices=(1,),
        )
        mtp_draft_stage = bindings.bind_model(
            TranscribeMTPDraftStage(metadata, head_bits=head_bits, act_bits=act_bits), logical_prefix="mtp_draft"
        )
        head_stage = bindings.bind_model(
            TranscribeVerifyHead(metadata, head_bits=head_bits, act_bits=act_bits), logical_prefix="verify_head"
        )

        builder = tir.GraphBuilder(
            {
                "inputs_embeds": tir.TensorSpec((1, 1, hidden)),
                "past_seq_length": tir.TensorSpec((1,), "int32"),
                "current_input_length": tir.TensorSpec((1,), "int32"),
                "mtp_inputs_embeds": tir.TensorSpec((1, 2, hidden)),
                "previous_hidden": tir.TensorSpec((1, 2, hidden)),
                "mtp_past_length": tir.TensorSpec((1,), "int32"),
                "mtp_current_input_length": tir.TensorSpec((1,), "int32"),
            }
        )
        inputs_embeds, past, current, mtp_embeds, prev_h, mtp_past, mtp_cur = builder.inputs
        mtp_h = builder.call(mtp_attn_stage, mtp_embeds, prev_h, mtp_past, mtp_cur, outputs=1)
        mtp_h = builder.call(mtp_moe_stage, mtp_h, outputs=1)
        draft_id, h = builder.call(mtp_draft_stage, mtp_h, mtp_cur, inputs_embeds, outputs=2)

        mamba_outs: dict[str, tir.TensorHandle] = {}
        for index, (kind, stage) in enumerate(zip(pattern, stages, strict=True)):
            if kind == "M":
                h, c1, s1, c2, s2 = builder.call(stage, h, outputs=5)
                mamba_outs[f"conv_1_{index}"] = c1
                mamba_outs[f"ssm_1_{index}"] = s1
                mamba_outs[f"conv_2_{index}"] = c2
                mamba_outs[f"ssm_2_{index}"] = s2
            elif kind == "*":
                h = builder.call(stage, h, past, current, outputs=1)
            else:
                h = builder.call(stage, h, outputs=1)

        logits, hidden_1, hidden_2 = builder.call(head_stage, h, outputs=3)
        raw_program = builder.build(
            {"logits": logits, "draft_id": draft_id, "hidden_1": hidden_1, "hidden_2": hidden_2, **mamba_outs}
        )
    else:
        head_stage = bindings.bind_model(
            TranscribePrefillHead(metadata, head_bits=head_bits, act_bits=act_bits), logical_prefix="prefill_head"
        )
        builder = tir.GraphBuilder(
            {
                "inputs_embeds": tir.TensorSpec((1, sequence_length, hidden)),
                "past_seq_length": tir.TensorSpec((1,), "int32"),
                "current_input_length": tir.TensorSpec((1,), "int32"),
                "linear_mask": tir.TensorSpec((1, 1, sequence_length)),
                "teacher_embeddings": tir.TensorSpec((1, sequence_length, hidden)),
                "mtp_current_input_length": tir.TensorSpec((1,), "int32"),
            }
        )
        inputs_embeds, past, current, linear_mask, teacher_embeds, mtp_cur = builder.inputs
        h = inputs_embeds
        mamba_outs = {}
        for index, (kind, stage) in enumerate(zip(pattern, stages, strict=True)):
            if kind == "M":
                h, conv_out = builder.call(stage, h, linear_mask, current, outputs=2)
                mamba_outs[f"conv_out_{index}"] = conv_out
            elif kind == "*":
                h = builder.call(stage, h, past, current, outputs=1)
            else:
                h = builder.call(stage, h, outputs=1)
        normed_h, hidden_out, logits = builder.call(head_stage, h, current, outputs=3)
        mtp_hidden_out = builder.call(mtp_attn_stage, teacher_embeds, normed_h, past, mtp_cur, outputs=1)
        raw_program = builder.build(
            {"logits": logits, "hidden_out": hidden_out, "mtp_hidden_out": mtp_hidden_out, **mamba_outs}
        )

    base_inputs = (
        [
            "inputs_embeds",
            "past_seq_length",
            "current_input_length",
            "mtp_inputs_embeds",
            "previous_hidden",
            "mtp_past_length",
            "mtp_current_input_length",
        ]
        if sequence_length == 2
        else [
            "inputs_embeds",
            "past_seq_length",
            "current_input_length",
            "linear_mask",
            "teacher_embeddings",
            "mtp_current_input_length",
        ]
    )
    _, port_outputs = mtp_graph_names(metadata, sequence_length)
    program = replace(
        raw_program,
        dataflow=replace(
            raw_program.dataflow,
            port_names=tir.PortNaming(
                inputs=tuple(base_inputs),
                outputs=tuple(port_outputs),
                scratch="sdk_scratch",
                layer_input_format="{field}_{stage_name}",
            ),
        ),
    )
    return CraftGraphSpec(
        component="llm",
        bucket=sequence_length,
        name=graph_name,
        weight_group="llm",
        program=program,
        registry=bindings.finish(),
        compile_options=default_llm_build_options(
            num_layers=num_layers,
            cache_hmfp=False,
            loop_layout=None,
        ),
    )
