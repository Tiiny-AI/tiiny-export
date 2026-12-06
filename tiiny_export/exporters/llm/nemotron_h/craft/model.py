"""Nemotron-H Mamba2 with checkpoint-side per-head value padding."""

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
    Mamba2ChunkScan,
    Mamba2RecurrentScan,
    RMSNorm,
    SSFPLinear,
    Tensor,
    TensorTransform,
    add,
    concat,
    constant,
    exp,
    gather,
    mul,
    nn,
    relu,
    repeat_interleave,
    reshape,
    silu,
    softplus,
    sub,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.ssfp import SSFPLinearWeights

from .weights import CumulativeOperand, Ones, Triangle


T = TypeVar("T")


@dataclass(frozen=True)
class MambaCachePorts(Generic[T]):
    conv_x: T
    conv_bc: T
    state: T


@dataclass(frozen=True)
class AttentionCachePorts(Generic[T]):
    key: T
    value: T


@dataclass(frozen=True)
class NemotronHCraftConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    attention_head_dim: int
    mamba_num_heads: int
    mamba_head_dim: int
    n_groups: int
    ssm_state_size: int
    conv_kernel: int
    layer_norm_epsilon: float
    vocab_size: int
    max_position_embeddings: int
    hybrid_override_pattern: str
    use_conv_bias: bool = True
    tie_word_embeddings: bool = False

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> NemotronHCraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if raw.get("model_type") != "nemotron_h":
            raise ValueError("expected a Nemotron-H checkpoint")
        if any(
            raw.get(name, False)
            for name in ("use_bias", "mamba_proj_bias", "attention_bias", "mlp_bias", "residual_in_fp32")
        ):
            raise ValueError("Nemotron-H requires bias-free projections and native residual dtype")
        if raw.get("mlp_hidden_act", "relu2") != "relu2" or raw.get("mamba_hidden_act", "silu") != "silu":
            raise ValueError("Nemotron-H requires relu2 MLP and silu Mamba activation")
        if raw.get("mamba_dt_limit", [0.0, float("inf")]) != [0.0, float("inf")]:
            raise ValueError("Nemotron-H finite time-step clipping is not supported")
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__ if name in raw})

    @property
    def padded_head_dim(self) -> int:
        return (self.mamba_head_dim + 63) // 64 * 64

    def validate(self, *, sequence_lengths: tuple[int, ...]) -> None:
        dimensions = (
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.attention_head_dim,
            self.mamba_num_heads,
            self.mamba_head_dim,
            self.n_groups,
            self.ssm_state_size,
            self.conv_kernel,
            self.vocab_size,
            self.max_position_embeddings,
        )
        if any(type(size) is not int or size < 1 for size in dimensions):
            raise ValueError("Nemotron-H dimensions must be positive integers")
        if (
            self.hidden_size % 64
            or self.intermediate_size % 64
            or self.ssm_state_size % 64
            or self.attention_head_dim % 64
        ):
            raise ValueError("Nemotron-H hidden, MLP, state and attention widths must be 64-aligned")
        if (
            self.mamba_num_heads % 32
            or self.mamba_num_heads % self.n_groups
            or self.num_attention_heads % self.num_key_value_heads
        ):
            raise ValueError("unsupported Nemotron-H head grouping")
        if self.conv_kernel != 4 or not math.isfinite(self.layer_norm_epsilon) or self.layer_norm_epsilon <= 0:
            raise ValueError("Nemotron-H requires four-tap convolution and positive finite norm epsilon")
        if len(self.hybrid_override_pattern) != self.num_hidden_layers or set(self.hybrid_override_pattern) - set(
            "M-*"
        ):
            raise ValueError("Nemotron-H hybrid pattern must contain one M, - or * per layer")
        if not sequence_lengths or any(
            length != 1 and (length < 64 or length % 64 or length > 8192) for length in sequence_lengths
        ):
            raise ValueError("Nemotron-H buckets must be 1 or a multiple of 64 up to 8192")
        if max(sequence_lengths) > self.max_position_embeddings:
            raise ValueError("Nemotron-H bucket exceeds checkpoint capacity")


class NemotronDepthwiseConv(nn.Module):
    """Four-tap causal tail; weights and histories are already channel padded."""

    def __init__(self, channels: int, sequence_length: int, *, bias: bool) -> None:
        self.channels = channels
        self.sequence_length = sequence_length
        self.weight = nn.Parameter((channels, 1, 4))
        self.bias = nn.Parameter((channels,)) if bias else None

    def forward(self, history: Tensor) -> Tensor:
        weight = constant(self.weight.value())
        output = mul(
            Slice(2, 1, 1 + self.sequence_length)(history), reshape(Slice(2, 0, 1)(weight), (1, self.channels, 1))
        )
        for tap in range(1, 4):
            output = add(
                output,
                mul(
                    Slice(2, 1 + tap, 1 + tap + self.sequence_length)(history),
                    reshape(Slice(2, tap, tap + 1)(weight), (1, self.channels, 1)),
                ),
            )
        if self.bias is not None:
            output = add(output, reshape(constant(self.bias.value()), (1, self.channels, 1)))
        return silu(output)


class NemotronGatedNorm(nn.Module):
    """Group RMS after gating; compensate for zero lanes in each padded head."""

    def __init__(self, config: NemotronHCraftConfig, sequence_length: int) -> None:
        heads, original, padded = config.mamba_num_heads, config.mamba_head_dim, config.padded_head_dim
        self.sequence_length = sequence_length
        self.groups = config.n_groups
        self.group_size = heads * padded // self.groups
        ratio = original / padded
        self.operator = RMSNorm(self.group_size, eps=config.layer_norm_epsilon * ratio)
        self.unit_weight = DerivedConstant(
            f"model.mamba.norm_ones.{self.group_size}", (self.group_size,), "float16", Ones(self.group_size)
        )
        self.weight = nn.Parameter(
            (heads * padded,),
            binding=CheckpointBinding(
                "weight",
                (
                    TensorTransform("reshape", (heads, original)),
                    TensorTransform.pad(axis=1, after=padded - original),
                    TensorTransform("reshape", (heads * padded,)),
                    TensorTransform.scale(math.sqrt(ratio)),
                ),
            ),
        )

    def forward(self, value: Tensor, gate: Tensor) -> Tensor:
        gated = mul(value, silu(gate))
        grouped = reshape(gated, (1, self.sequence_length, self.groups, self.group_size))
        normalized = self.operator(grouped, self.unit_weight.value())
        return mul(
            reshape(normalized, (1, self.sequence_length, self.groups * self.group_size)), constant(self.weight.value())
        )


class NemotronMamba2(nn.Module):
    """Source Mamba2 equations, with an explicit plan for every fused source range."""

    def __init__(self, config: NemotronHCraftConfig, *, sequence_length: int, bits: int) -> None:
        config.validate(sequence_lengths=(sequence_length,))
        self.config = config
        self.sequence_length = sequence_length
        heads, original, padded = config.mamba_num_heads, config.mamba_head_dim, config.padded_head_dim
        hidden, source_width, width = config.hidden_size, heads * original, heads * padded
        bc_width = 2 * config.n_groups * config.ssm_state_size
        self.gate_proj = nn.Linear(hidden, width, bits=bits, bias=False)
        self.x_proj = nn.Linear(hidden, width, bits=bits, bias=False)
        self.bc_proj = nn.Linear(hidden, bc_width, bits=bits, bias=False)
        self.dt_proj = nn.Linear(hidden, heads, bits=bits, bias=False)
        self.out_proj = nn.Linear(width, hidden, bits=bits, bias=False)
        self.conv_x = NemotronDepthwiseConv(width, sequence_length, bias=config.use_conv_bias)
        self.conv_bc = NemotronDepthwiseConv(bc_width, sequence_length, bias=config.use_conv_bias)
        self.norm = NemotronGatedNorm(config, sequence_length)
        self.A = nn.Parameter(
            (heads,), binding=CheckpointBinding("A_log", (TensorTransform.exp(), TensorTransform.scale(-1.0)))
        )
        self.D = nn.Parameter((heads,))
        self.dt_bias = nn.Parameter((heads,))
        plans = {}
        for name, begin, length in (
            ("gate_proj", 0, source_width),
            ("x_proj", source_width, source_width),
            ("bc_proj", 2 * source_width, bc_width),
            ("dt_proj", 2 * source_width + bc_width, heads),
        ):
            transforms = (TensorTransform.narrow(axis=0, start=begin, length=length),)
            if name in ("gate_proj", "x_proj"):
                transforms += (
                    TensorTransform("reshape", (heads, original, hidden)),
                    TensorTransform.pad(axis=1, after=padded - original),
                    TensorTransform("reshape", (width, hidden)),
                )
            plans[f"{name}.weight"] = CheckpointBinding("in_proj.weight", transforms)
        plans["out_proj.weight"] = CheckpointBinding(
            "out_proj.weight",
            (
                TensorTransform("reshape", (hidden, heads, original)),
                TensorTransform.pad(axis=2, after=padded - original),
                TensorTransform("reshape", (hidden, width)),
            ),
        )
        for suffix in ("weight", "bias") if config.use_conv_bias else ("weight",):
            tail = (1, 4) if suffix == "weight" else ()
            plans[f"conv_x.{suffix}"] = CheckpointBinding(
                f"conv1d.{suffix}",
                (
                    TensorTransform.narrow(axis=0, start=0, length=source_width),
                    TensorTransform("reshape", (heads, original, *tail)),
                    TensorTransform.pad(axis=1, after=padded - original),
                    TensorTransform("reshape", (width, *tail)),
                ),
            )
            plans[f"conv_bc.{suffix}"] = CheckpointBinding(
                f"conv1d.{suffix}", (TensorTransform.narrow(axis=0, start=source_width, length=bc_width),)
            )
        self.set_checkpoint_bindings(plans)
        self.conv_tail = DynamicSlice(4, 2)
        if sequence_length == 1:
            self.scan = Mamba2RecurrentScan()
        else:
            self.scan = Mamba2ChunkScan(sequence_length // 64, heads, config.ssm_state_size, padded)
            self.cumsum = SSFPLinear(64, 64, bits=bits)
            self.cumsum_mantissa = DerivedConstant(
                f"model.mamba.cumsum{bits}.mantissa", (1, 64, 64), "int8", CumulativeOperand(bits, "mantissa")
            )
            self.cumsum_scale = DerivedConstant(
                f"model.mamba.cumsum{bits}.scale", (1, 1, 64), "float16", CumulativeOperand(bits, "scale")
            )
            self.triangle = DerivedConstant("model.mamba.triangle", (64, 64), "float16", Triangle())

    def forward(
        self, hidden: Tensor, mask: Tensor, current: Tensor, ports: MambaCachePorts[Tensor]
    ) -> tuple[Tensor, ...]:
        config, sequence = self.config, self.sequence_length
        heads, dk, dv = config.mamba_num_heads, config.ssm_state_size, config.padded_head_dim
        width, grouped = heads * dv, config.n_groups * dk
        hidden = mul(hidden, reshape(mask, (1, sequence, 1)))
        gate = self.gate_proj(hidden)
        raw_x, raw_bc = (transpose(module(hidden), (0, 2, 1)) for module in (self.x_proj, self.bc_proj))
        history_x, history_bc = concat((ports.conv_x, raw_x), 2), concat((ports.conv_bc, raw_bc), 2)
        next_x, next_bc = self.conv_tail(history_x, current), self.conv_tail(history_bc, current)
        x = reshape(transpose(self.conv_x(history_x), (0, 2, 1)), (1, sequence, heads, dv))
        bc = transpose(self.conv_bc(history_bc), (0, 2, 1))
        key = reshape(Slice(2, 0, grouped)(bc), (1, sequence, config.n_groups, dk))
        query = reshape(Slice(2, grouped, 2 * grouped)(bc), (1, sequence, config.n_groups, dk))
        key = repeat_interleave(key, heads // config.n_groups, dim=2)
        query = repeat_interleave(query, heads // config.n_groups, dim=2)
        dt = mul(softplus(add(self.dt_proj(hidden), constant(self.dt_bias.value()))), reshape(mask, (1, sequence, 1)))
        decay = mul(dt, reshape(constant(self.A.value()), (1, 1, heads)))
        value = mul(x, reshape(dt, (1, sequence, heads, 1)))
        query, key, value = (transpose(tensor, (0, 2, 1, 3)) for tensor in (query, key, value))
        decay = transpose(decay, (0, 2, 1))
        if sequence == 1:
            core, state = self.scan(query, key, value, decay, ports.state)
        else:
            chunks = sequence // 64
            query, key = (reshape(tensor, (1, heads, chunks, 64, dk)) for tensor in (query, key))
            value = reshape(value, (1, heads, chunks, 64, dv))
            cumulative = self.cumsum(
                reshape(decay, (1, heads, chunks, 64)),
                SSFPLinearWeights(
                    self.cumsum_mantissa.value(),
                    self.cumsum_scale.value(),
                ),
            )
            triangle = self.triangle.value()
            delta = sub(reshape(cumulative, (1, heads, chunks, 64, 1)), reshape(cumulative, (1, heads, chunks, 1, 64)))
            decay_mask = mul(exp(mul(delta, triangle)), triangle)
            core = self.scan(query, key, value, decay_mask, triangle, cumulative, ports.state)
            core = reshape(core, (1, heads, sequence, dv))
        core = transpose(core, (0, 2, 1, 3))
        core = add(core, mul(x, reshape(constant(self.D.value()), (1, 1, heads, 1))))
        output = self.out_proj(self.norm(reshape(core, (1, sequence, width)), gate))
        output = mul(output, reshape(mask, (1, sequence, 1)))
        if sequence == 1:
            return output, next_x, next_bc, state
        return output, next_x, next_bc


class NemotronMambaLayer(nn.Model):
    def __init__(self, config: NemotronHCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = NemotronMamba2(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self, hidden: Tensor, mask: Tensor, current: Tensor, ports: MambaCachePorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        output, conv_x, conv_bc = self.mixer(self.norm(hidden), mask, current, ports)
        return add(hidden, output), conv_x, conv_bc


class NemotronMambaDecodeLayer(NemotronMambaLayer):
    def forward(
        self, hidden: Tensor, mask: Tensor, current: Tensor, ports: MambaCachePorts[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        output, conv_x, conv_bc, state = self.mixer(self.norm(hidden), mask, current, ports)
        return add(hidden, output), conv_x, conv_bc, state


class NemotronAttention(nn.Module):
    """Causal GQA without rotary embeddings or a query/key normalization."""

    def __init__(self, config: NemotronHCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.heads, self.kv_heads, self.head_dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.attention_head_dim,
        )
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(
            num_heads=self.heads, num_kv_heads=self.kv_heads, is_causal=True, q_bits=8, k_bits=8, v_bits=8, p_bits=8
        )

    def forward(
        self, hidden: Tensor, past: Tensor, current: Tensor, ports: AttentionCachePorts[Tensor]
    ) -> Tensor:
        query = transpose(
            reshape(self.q_proj(hidden), (1, self.sequence_length, self.heads, self.head_dim)), (0, 2, 1, 3)
        )
        key, value = (
            transpose(
                reshape(projection(hidden), (1, self.sequence_length, self.kv_heads, self.head_dim)), (0, 2, 1, 3)
            )
            for projection in (self.k_proj, self.v_proj)
        )
        key = self.cache(key, ports.key, valid_length=past, current_length=current)
        value = self.cache(value, ports.value, valid_length=past, current_length=current)
        output = self.attention(query, key, value, past_seq_length=past, current_input_length=current)
        return self.o_proj(
            reshape(transpose(output, (0, 2, 1, 3)), (1, self.sequence_length, self.heads * self.head_dim))
        )


class NemotronAttentionLayer(nn.Model):
    def __init__(self, config: NemotronHCraftConfig, *, sequence_length: int, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = NemotronAttention(config, sequence_length=sequence_length, bits=bits)

    def forward(
        self, hidden: Tensor, past: Tensor, current: Tensor, ports: AttentionCachePorts[Tensor]
    ) -> Tensor:
        return add(hidden, self.mixer(self.norm(hidden), past, current, ports))


class NemotronMLP(nn.Module):
    def __init__(self, config: NemotronHCraftConfig, *, bits: int) -> None:
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        value = relu(self.up_proj(hidden))
        return self.down_proj(mul(value, value))


class NemotronMLPLayer(nn.Model):
    def __init__(self, config: NemotronHCraftConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = NemotronMLP(config, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return add(hidden, self.mixer(self.norm(hidden)))


class NemotronHead(nn.Model):
    def __init__(self, config: NemotronHCraftConfig, *, bits: int) -> None:
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("backbone.norm_f.weight", absolute=True),
                "lm_head.weight": CheckpointBinding(
                    "backbone.embeddings.weight" if config.tie_word_embeddings else "lm_head.weight", absolute=True
                ),
            }
        )

    def forward(self, hidden: Tensor, current: Tensor) -> Tensor:
        return self.lm_head(self.norm(gather(hidden, sub(current, 1), dim=1)))
