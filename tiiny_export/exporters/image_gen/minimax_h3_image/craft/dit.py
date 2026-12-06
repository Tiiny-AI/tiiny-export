"""MiniMax H3 Image DiT denoiser (50L + 6-head PDD) and image patch projection."""

from __future__ import annotations

from dataclasses import dataclass, replace

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    RoPE,
    Slice,
    Tensor,
    TensorTransform,
    add,
    mul,
    nn,
    reduce_sum,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class DiTConfig:
    hidden_size: int = 5376
    num_layers: int = 50
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    in_channels: int = 24
    patch_size: tuple[int, int, int] = (1, 2, 2)
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    num_pdd_heads: int = 6
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    residual_scale: float = 1024.0

    @classmethod
    def from_dict(cls, data: dict) -> DiTConfig:
        values = {name: data[name] for name in cls.__dataclass_fields__ if name in data and data[name] is not None}
        if "patch_size" in values:
            values["patch_size"] = tuple(int(v) for v in values["patch_size"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.num_layers,
                self.num_attention_heads,
                self.attention_head_dim,
                self.ffn_dim,
                self.in_channels,
                self.freq_dim,
                self.time_embed_hidden_dim,
                self.time_embed_dim,
                self.rope_freq_dim,
                self.num_pdd_heads,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image DiT dimensions and layer counts must be positive")
        if self.attention_head_dim % 64 or not 0 < self.rotary_dim <= self.attention_head_dim or self.rotary_dim % 2:
            raise ValueError("MiniMax H3 Image DiT requires 64-aligned heads and even partial rotary_dim")
        integer = int(self.residual_scale)
        if self.residual_scale != integer or integer < 1 or integer & (integer - 1):
            raise ValueError("residual_scale must be a positive power of two")

    @property
    def rotary_dim(self) -> int:
        return 6 * self.rope_freq_dim

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]


def _partial_rope_permutation(head_dim: int, rotary_dim: int) -> tuple[int, ...]:
    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    return (
        *range(0, half),
        *range(rotary_dim, rotary_dim + tail // 2),
        *range(half, rotary_dim),
        *range(rotary_dim + tail // 2, head_dim),
    )


class H3ImageProjection(nn.Model):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        if config.patch_dim % 64 == 0:
            self.proj_in = nn.Linear(config.patch_dim, config.hidden_size, bias=True, bits=bits)
        else:
            # patch_dim=96 is not a multiple of 64; keep this tiny patch projection in FP16.
            self.proj_in = nn.Linear(config.patch_dim, config.hidden_size, bias=True, precision=None)
        self.set_checkpoint_bindings(
            {
                "proj_in.weight": CheckpointBinding("proj_in.weight", absolute=True),
                "proj_in.bias": CheckpointBinding("proj_in.bias", absolute=True),
            }
        )

    def forward(self, image_tokens: Tensor) -> Tensor:
        return self.proj_in(image_tokens)


class H3DenoiserEntry(nn.Model):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.residual_multiplier = 1.0 / config.residual_scale
        self.linear_1 = nn.Linear(config.freq_dim, config.time_embed_hidden_dim, bias=True, bits=bits)
        self.linear_2 = nn.Linear(config.time_embed_hidden_dim, config.time_embed_dim, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "linear_1.weight": CheckpointBinding("time_embedder.linear_1.weight", absolute=True),
                "linear_1.bias": CheckpointBinding("time_embedder.linear_1.bias", absolute=True),
                "linear_2.weight": CheckpointBinding("time_embedder.linear_2.weight", absolute=True),
                "linear_2.bias": CheckpointBinding("time_embedder.linear_2.bias", absolute=True),
            }
        )

    def forward(
        self,
        hidden_states: Tensor,
        timestep_features: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        temb = self.linear_2(silu(self.linear_1(timestep_features)))
        scaled_hidden = mul(hidden_states, self.residual_multiplier)
        cos_t = transpose(rope_cos, (0, 2, 1, 3))
        sin_t = transpose(rope_sin, (0, 2, 1, 3))
        return scaled_hidden, temb, cos_t, sin_t


class H3DenoiserQKV(nn.Module):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.width = config.attention_head_dim
        inner = self.heads * self.width
        self.to_q = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.to_k = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.to_v = nn.Linear(config.hidden_size, inner, bias=False, bits=bits)
        self.norm_q = nn.RMSNorm(self.width, eps=config.qk_norm_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=config.qk_norm_eps)

        perm = _partial_rope_permutation(self.width, config.rotary_dim)
        qk_layout = (
            TensorTransform("reshape", (self.heads, self.width, config.hidden_size)),
            TensorTransform.take(axis=1, indices=perm),
            TensorTransform("reshape", (inner, config.hidden_size)),
        )
        norm_layout = (TensorTransform.take(axis=0, indices=perm),)
        self.set_checkpoint_bindings(
            {
                "to_q.weight": CheckpointBinding("to_q.weight", qk_layout),
                "to_k.weight": CheckpointBinding("to_k.weight", qk_layout),
                "norm_q.weight": CheckpointBinding("norm_q.weight", norm_layout),
                "norm_k.weight": CheckpointBinding("norm_k.weight", norm_layout),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        query = self.norm_q(reshape(self.to_q(hidden), (1, self.length, self.heads, self.width)))
        key = self.norm_k(reshape(self.to_k(hidden), (1, self.length, self.heads, self.width)))
        value = transpose(reshape(self.to_v(hidden), (1, self.length, self.heads, self.width)), (0, 2, 1, 3))
        query = transpose(RoPE()(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(RoPE()(key, rope_cos, rope_sin), (0, 2, 1, 3))
        return query, key, value


class H3DenoiserOutputProjection(nn.Module):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.to_out = nn.Linear(
            config.num_attention_heads * config.attention_head_dim, config.hidden_size, bias=False, bits=bits
        )
        self.set_checkpoint_bindings(
            {
                "to_out.weight": CheckpointBinding(
                    "to_out.0.weight", (TensorTransform.scale(1.0 / config.residual_scale),)
                ),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.to_out(hidden)


class H3DenoiserAttention(H3DenoiserQKV):
    """Monolithic reference; production scheduling separates projection and attention."""

    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        super().__init__(config, length, bits)
        self.to_out = nn.Linear(self.heads * self.width, config.hidden_size, bias=False, bits=bits)
        self.attention = FlashAttention(self.heads, is_causal=False, scale=self.width**-0.5)
        self.set_checkpoint_bindings(
            {
                **{name: replace(binding, absolute=False) for name, binding in self.checkpoint_bindings().items()},
                "to_out.weight": CheckpointBinding(
                    "to_out.0.weight", (TensorTransform.scale(1.0 / config.residual_scale),)
                ),
            }
        )

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor, attention_mask: Tensor) -> Tensor:
        query, key, value = super().forward(hidden, rope_cos, rope_sin)
        attended = self.attention(query, key, value, mask=attention_mask)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        return self.to_out(merged)


class H3DenoiserFeedForward(nn.Module):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.up = nn.Linear(config.hidden_size, config.ffn_dim, bias=False, bits=bits)
        self.gate = nn.Linear(config.hidden_size, config.ffn_dim, bias=False, bits=bits)
        self.down = nn.Linear(config.ffn_dim, config.hidden_size, bias=False, bits=bits)
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (
                        TensorTransform.narrow(axis=0, start=0, length=config.ffn_dim),
                        TensorTransform.scale(1.0 / config.residual_scale),
                    ),
                ),
                "gate.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=config.ffn_dim, length=config.ffn_dim),),
                ),
                "down.weight": CheckpointBinding("net.2.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(self.up(hidden), silu(self.gate(hidden))))


def _select_modulation(
    selector_cols: tuple[Tensor, ...],
    modulation: Tensor,
    component: int,
    hidden_size: int,
) -> Tensor:
    # modulation: (6, 6, H); selector_cols: 6 tensors of shape (1, S, 1)
    comp_slice = Slice(1, component, component + 1)(modulation)
    value = mul(selector_cols[0], reshape(Slice(0, 0, 1)(comp_slice), (1, 1, hidden_size)))
    for row in range(1, 6):
        term = mul(selector_cols[row], reshape(Slice(0, row, row + 1)(comp_slice), (1, 1, hidden_size)))
        value = add(value, term)
    return value


class H3DenoiserBlock(nn.Model):
    def __init__(
        self,
        config: DiTConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.length = length
        self.hidden_size = config.hidden_size
        scaled_eps = config.norm_eps / (config.residual_scale * config.residual_scale)
        self.adaln_proj = nn.Linear(config.time_embed_dim, 3 * 6 * config.hidden_size, bias=True, bits=bits)
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.attn = H3DenoiserAttention(config, length, bits if attention_bits is None else attention_bits)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.ff = H3DenoiserFeedForward(config, bits if ffn_bits is None else ffn_bits)
        self.set_checkpoint_bindings(
            {
                "adaln_proj.weight": CheckpointBinding("adaln_proj.linear.weight"),
                "adaln_proj.bias": CheckpointBinding("adaln_proj.linear.bias"),
            }
        )

    def forward(
        self,
        hidden: Tensor,
        temb: Tensor,
        adaln_selector: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        modulation = reshape(self.adaln_proj(silu(temb)), (6, 6, self.hidden_size))
        cols = tuple(reshape(Slice(1, row, row + 1)(adaln_selector), (1, self.length, 1)) for row in range(6))
        shift1 = _select_modulation(cols, modulation, 0, self.hidden_size)
        scale1 = _select_modulation(cols, modulation, 1, self.hidden_size)
        gate1 = _select_modulation(cols, modulation, 2, self.hidden_size)
        normed1 = add(mul(self.norm1(hidden), add(scale1, 1.0)), shift1)
        residual = add(hidden, mul(self.attn(normed1, rope_cos, rope_sin, attention_mask), gate1))

        shift2 = _select_modulation(cols, modulation, 3, self.hidden_size)
        scale2 = _select_modulation(cols, modulation, 4, self.hidden_size)
        gate2 = _select_modulation(cols, modulation, 5, self.hidden_size)
        normed2 = add(mul(self.norm2(residual), add(scale2, 1.0)), shift2)
        return add(residual, mul(self.ff(normed2), gate2))


class H3DenoiserExit(nn.Model):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.hidden_size = config.hidden_size
        self.num_pdd_heads = config.num_pdd_heads
        self.patch_dim = config.patch_dim
        scaled_eps = config.final_norm_eps / (config.residual_scale * config.residual_scale)
        self.norm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.linear = nn.Linear(config.time_embed_dim, 2 * config.hidden_size, bias=True, bits=bits)
        self.pdd_output = nn.Linear(
            config.hidden_size,
            config.num_pdd_heads * config.patch_dim,
            bias=True,
            bits=bits,
        )
        weight_sources = tuple(f"pdd_proj_out.{idx}.weight" for idx in range(config.num_pdd_heads))
        bias_sources = tuple(f"pdd_proj_out.{idx}.bias" for idx in range(config.num_pdd_heads))
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("norm_out.norm.weight", absolute=True),
                "linear.weight": CheckpointBinding("norm_out.linear.weight", absolute=True),
                "linear.bias": CheckpointBinding("norm_out.linear.bias", absolute=True),
                "pdd_output.weight": CheckpointBinding(
                    weight_sources, (TensorTransform("concat", (0,)),), absolute=True
                ),
                "pdd_output.bias": CheckpointBinding(bias_sources, (TensorTransform("concat", (0,)),), absolute=True),
            }
        )

    def forward(self, hidden: Tensor, temb: Tensor, adaln_selector: Tensor) -> Tensor:
        modulation = self.linear(silu(temb))
        ts = reduce_sum(reshape(adaln_selector, (self.length, 2, 3)), dim=2)
        ts0 = reshape(Slice(1, 0, 1)(ts), (1, self.length, 1))
        ts1 = reshape(Slice(1, 1, 2)(ts), (1, self.length, 1))
        m0 = reshape(Slice(0, 0, 1)(modulation), (1, 1, 2 * self.hidden_size))
        m1 = reshape(Slice(0, 1, 2)(modulation), (1, 1, 2 * self.hidden_size))
        values = add(mul(ts0, m0), mul(ts1, m1))
        shift = Slice(2, 0, self.hidden_size)(values)
        scale = Slice(2, self.hidden_size, 2 * self.hidden_size)(values)
        normed = add(mul(self.norm(hidden), add(scale, 1.0)), shift)
        return reshape(self.pdd_output(normed), (1, self.length, self.num_pdd_heads, self.patch_dim))


def build_image_projection(
    config: DiTConfig,
    *,
    image_token_capacity: int,
    bits: int = 4,
    name: str | None = None,
) -> ComponentGraph:
    if image_token_capacity < 1:
        raise ValueError("image_token_capacity must be positive")
    builder = GraphBuilder(bits)
    inputs = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.patch_dim), "float16"),
    }
    outputs = {
        "image_embeds": tir.TensorSpec((1, image_token_capacity, config.hidden_size), "float16"),
    }
    proj_stage = builder.stage(H3ImageProjection(config, bits))
    graph = tir.GraphBuilder(inputs)
    (image_tokens,) = graph.inputs
    image_embeds = graph.call(proj_stage, image_tokens, outputs=1)
    return builder.finish(
        name or f"minimax_h3_image_image_projection_i{image_token_capacity}",
        "image_projection",
        graph.build({"image_embeds": image_embeds}),
        inputs,
        outputs,
    )


def build_monolithic_denoiser(
    config: DiTConfig,
    *,
    packed_length: int,
    bits: int = 4,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    sensitive_bits: int = 8,
    name: str | None = None,
) -> ComponentGraph:
    if packed_length <= 0 or packed_length % 64:
        raise ValueError("packed_length must be a positive multiple of 64")
    if sensitive_bits not in (4, 8):
        raise ValueError("sensitive_bits must be 4 or 8")
    builder = GraphBuilder(bits)
    inputs = {
        "hidden_states": tir.TensorSpec((1, packed_length, config.hidden_size), "float16"),
        "timestep_features": tir.TensorSpec((2, config.freq_dim), "float16"),
        "adaln_selector": tir.TensorSpec((packed_length, 6), "float16"),
        "rope_cos": tir.TensorSpec((1, 1, packed_length, config.attention_head_dim), "float16"),
        "rope_sin": tir.TensorSpec((1, 1, packed_length, config.attention_head_dim), "float16"),
        "attention_mask": tir.TensorSpec((1, 1, 1, packed_length), "float16"),
    }
    outputs = {
        "image_velocities": tir.TensorSpec((1, packed_length, config.num_pdd_heads, config.patch_dim), "float16"),
    }
    entry_stage = builder.stage(H3DenoiserEntry(config, sensitive_bits))
    block_stage = builder.stage(
        H3DenoiserBlock(config, packed_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        prefix="transformer_blocks",
        indices=range(config.num_layers),
    )
    exit_stage = builder.stage(H3DenoiserExit(config, packed_length, sensitive_bits))

    graph = tir.GraphBuilder(inputs)
    (
        hidden_states,
        timestep_features,
        adaln_selector,
        rope_cos,
        rope_sin,
        attention_mask,
    ) = graph.inputs

    hidden, temb, cos_t, sin_t = graph.call(
        entry_stage, hidden_states, timestep_features, rope_cos, rope_sin, outputs=4
    )
    with graph.loop(config.num_layers):
        hidden = graph.call(block_stage, hidden, temb, adaln_selector, cos_t, sin_t, attention_mask, outputs=(hidden,))
    velocities = graph.call(exit_stage, hidden, temb, adaln_selector, outputs=1)

    return builder.finish(
        name or f"minimax_h3_image_denoiser_tok{packed_length}",
        "denoiser",
        graph.build({"image_velocities": velocities}),
        inputs,
        outputs,
    )
