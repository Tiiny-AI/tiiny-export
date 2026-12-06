"""HiDream-O1-Image Dev text-to-image and reference-conditioned denoiser Craft graphs."""

from __future__ import annotations

from dataclasses import dataclass

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    MaskedAdd,
    RoPE,
    Tensor,
    add,
    concat,
    group_matmul,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


DEFAULT_HIDDEN_STATE_SCALE = 32.0


@dataclass(frozen=True)
class DenoiserConfig:
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    patch_size: int = 32
    in_channels: int = 3
    timestep_frequency_dim: int = 256
    hidden_state_scale: float = DEFAULT_HIDDEN_STATE_SCALE

    @property
    def patch_dim(self) -> int:
        return self.patch_size * self.patch_size * self.in_channels

    @property
    def bottleneck_dim(self) -> int:
        return self.hidden_size // 4

    @classmethod
    def from_dict(cls, config: dict) -> DenoiserConfig:
        text_cfg = config.get("text_config", config)
        values = {name: text_cfg[name] for name in cls.__dataclass_fields__ if name in text_cfg}
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            )
            <= 0
        ):
            raise ValueError("HiDream denoiser dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("HiDream denoiser requires integral GQA and 64-aligned head_dim")
        if self.num_hidden_layers < 4:
            raise ValueError("HiDream denoiser requires at least 4 layers for DeepStack injection")
        if self.hidden_state_scale <= 0:
            raise ValueError("hidden_state_scale must be positive")


class DenoiserEntry(nn.Model):
    """Project timestep + pixel patches, concatenate [text, timestep, pixels], and scale residual stream."""

    def __init__(self, config: DenoiserConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.scale_inv = 1.0 / config.hidden_state_scale

        self.t_embedder1 = nn.Module()
        self.t_embedder1.mlp = nn.Module()
        setattr(
            self.t_embedder1.mlp,
            "0",
            nn.Linear(config.timestep_frequency_dim, config.hidden_size, bits=bits, bias=True),
        )
        setattr(
            self.t_embedder1.mlp,
            "2",
            nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True),
        )
        self.x_embedder = nn.Module()
        self.x_embedder.proj1 = nn.Linear(config.patch_dim, config.bottleneck_dim, bits=bits, bias=False)
        self.x_embedder.proj2 = nn.Linear(config.bottleneck_dim, config.hidden_size, bits=bits, bias=True)

    def forward(
        self,
        text_embeds: Tensor,
        pixel_patches: Tensor,
        timestep_frequency: Tensor,
        position_cos: Tensor,
        position_sin: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        t_fc1 = getattr(self.t_embedder1.mlp, "0")
        t_fc2 = getattr(self.t_embedder1.mlp, "2")
        timestep_embed = reshape(t_fc2(silu(t_fc1(timestep_frequency))), (1, 1, self.hidden_size))
        pixel_embeds = self.x_embedder.proj2(self.x_embedder.proj1(pixel_patches))
        hidden = mul(concat((text_embeds, timestep_embed, pixel_embeds), dim=1), self.scale_inv)
        cos = reshape(position_cos, (1, 1, self.sequence_length, self.head_dim))
        sin = reshape(position_sin, (1, 1, self.sequence_length, self.head_dim))
        return hidden, cos, sin


class DenoiserAttention(nn.Module):
    def __init__(self, config: DenoiserConfig, *, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale_inv = 1.0 / config.hidden_state_scale
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor, attention_mask: Tensor) -> Tensor:
        s, h, kvh, hd = self.sequence_length, self.heads, self.kv_heads, self.head_dim
        q = transpose(self.q_norm(reshape(self.q_proj(hidden), (1, s, h, hd))), (0, 2, 1, 3))
        k = transpose(self.k_norm(reshape(self.k_proj(hidden), (1, s, kvh, hd))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, s, kvh, hd)), (0, 2, 1, 3))
        q = mul(RoPE()(q, cos, sin), hd**-0.5)
        k = transpose(RoPE()(k, cos, sin), (0, 1, 3, 2))
        groups = h // kvh
        scores = group_matmul(q, k, groups, precision=HMFP(8, 8))
        probs = softmax(MaskedAdd()(scores, attention_mask), dim=-1)
        pv_prec = HMFP(8, 8) if s % 64 == 0 else None
        attended = group_matmul(probs, v, groups, precision=pv_prec)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, s, h * hd))
        return mul(self.o_proj(merged), self.scale_inv)


class DenoiserMLP(nn.Module):
    def __init__(self, config: DenoiserConfig, *, bits: int) -> None:
        self.scale_inv = 1.0 / config.hidden_state_scale
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gate = mul(silu(self.gate_proj(hidden)), self.scale_inv)
        return self.down_proj(mul(gate, self.up_proj(hidden)))


class DenoiserLayer(nn.Model):
    def __init__(
        self,
        config: DenoiserConfig,
        *,
        sequence_length: int,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.self_attn = DenoiserAttention(
            config,
            sequence_length=sequence_length,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.mlp = DenoiserMLP(config, bits=bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, cos: Tensor, sin: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cos, sin, attention_mask))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class DeepStackInject(nn.Model):
    """Inject a DeepStack visual residual into the prefix slice of the scaled hidden stream."""

    def __init__(self, *, text_sequence_length: int, total_sequence_length: int, hidden_state_scale: float) -> None:
        self.text_sequence_length = text_sequence_length
        self.total_sequence_length = total_sequence_length
        self.scale_inv = 1.0 / hidden_state_scale

    def forward(self, hidden: Tensor, deepstack_embed: Tensor) -> Tensor:
        text_states = slice_tensor(hidden, 1, 0, self.text_sequence_length)
        tail_states = slice_tensor(hidden, 1, self.text_sequence_length, self.total_sequence_length)
        updated_text = add(text_states, mul(deepstack_embed, self.scale_inv))
        return concat((updated_text, tail_states), dim=1)


class DenoiserHead(nn.Model):
    def __init__(
        self,
        config: DenoiserConfig,
        *,
        text_sequence_length: int,
        target_image_token_capacity: int,
        bits: int,
    ) -> None:
        self.image_start = text_sequence_length + 1
        self.image_end = self.image_start + target_image_token_capacity
        scaled_eps = config.rms_norm_eps / (config.hidden_state_scale * config.hidden_state_scale)
        self.norm = nn.RMSNorm(config.hidden_size, eps=scaled_eps)
        self.final_layer2 = nn.Module()
        self.final_layer2.linear = nn.Linear(config.hidden_size, config.patch_dim, bits=bits, bias=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.language_model.norm.weight"),
                "final_layer2.linear.weight": CheckpointBinding("model.final_layer2.linear.weight"),
                "final_layer2.linear.bias": CheckpointBinding("model.final_layer2.linear.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        normed = self.norm(hidden)
        target_hidden = slice_tensor(normed, 1, self.image_start, self.image_end)
        return self.final_layer2.linear(target_hidden)


def build_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 512,
    image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if text_sequence_length <= 0 or image_token_capacity <= 0:
        raise ValueError("text_sequence_length and image_token_capacity must be positive")
    sequence_length = text_sequence_length + 1 + image_token_capacity
    builder = GraphBuilder(bits)
    entry = builder.stage(DenoiserEntry(config, sequence_length=sequence_length, bits=bits), "model")
    layers = builder.stage(
        DenoiserLayer(
            config,
            sequence_length=sequence_length,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "model.language_model.layers",
        indices=range(config.num_hidden_layers),
    )
    head = builder.stage(
        DenoiserHead(
            config,
            text_sequence_length=text_sequence_length,
            target_image_token_capacity=image_token_capacity,
            bits=bits,
        )
    )

    inputs = {
        "text_embeds": tir.TensorSpec((1, text_sequence_length, config.hidden_size)),
        "pixel_patches": tir.TensorSpec((1, image_token_capacity, config.patch_dim)),
        "timestep_frequency": tir.TensorSpec((1, config.timestep_frequency_dim)),
        "position_cos": tir.TensorSpec((1, sequence_length, config.head_dim)),
        "position_sin": tir.TensorSpec((1, sequence_length, config.head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, sequence_length)),
    }
    graph = tir.GraphBuilder(inputs)
    text_embeds, pixel_patches, timestep_frequency, position_cos, position_sin, attention_mask = graph.inputs
    hidden, cos, sin = graph.call(
        entry,
        text_embeds,
        pixel_patches,
        timestep_frequency,
        position_cos,
        position_sin,
        outputs=3,
    )
    with graph.loop(config.num_hidden_layers):
        hidden = graph.call(layers, hidden, cos, sin, attention_mask, outputs=(hidden,))
    x_pred = graph.call(head, hidden, outputs=1)
    program = graph.build({"x_pred": x_pred})
    return builder.finish(
        f"denoiser_t{text_sequence_length}_i{image_token_capacity}",
        "denoiser",
        program,
        inputs,
        {"x_pred": tir.TensorSpec((1, image_token_capacity, config.patch_dim))},
    )


def build_reference_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 704,
    target_image_token_capacity: int = 4224,
    reference_image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if text_sequence_length <= 0 or target_image_token_capacity <= 0 or reference_image_token_capacity <= 0:
        raise ValueError("reference denoiser capacities must be positive")
    pixel_capacity = target_image_token_capacity + reference_image_token_capacity
    sequence_length = text_sequence_length + 1 + pixel_capacity
    builder = GraphBuilder(bits)
    entry = builder.stage(DenoiserEntry(config, sequence_length=sequence_length, bits=bits), "model")
    inject = builder.stage(
        DeepStackInject(
            text_sequence_length=text_sequence_length,
            total_sequence_length=sequence_length,
            hidden_state_scale=config.hidden_state_scale,
        )
    )
    head_layers = tuple(
        builder.stage(
            DenoiserLayer(
                config,
                sequence_length=sequence_length,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
            ),
            "model.language_model.layers",
            indices=(layer_idx,),
        )
        for layer_idx in range(3)
    )
    tail_layers = builder.stage(
        DenoiserLayer(
            config,
            sequence_length=sequence_length,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        ),
        "model.language_model.layers",
        indices=range(3, config.num_hidden_layers),
    )
    head = builder.stage(
        DenoiserHead(
            config,
            text_sequence_length=text_sequence_length,
            target_image_token_capacity=target_image_token_capacity,
            bits=bits,
        )
    )

    inputs = {
        "text_embeds": tir.TensorSpec((1, text_sequence_length, config.hidden_size)),
        "pixel_patches": tir.TensorSpec((1, pixel_capacity, config.patch_dim)),
        "timestep_frequency": tir.TensorSpec((1, config.timestep_frequency_dim)),
        "position_cos": tir.TensorSpec((1, sequence_length, config.head_dim)),
        "position_sin": tir.TensorSpec((1, sequence_length, config.head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, sequence_length)),
        "deepstack_visual_embed_0": tir.TensorSpec((1, text_sequence_length, config.hidden_size)),
        "deepstack_visual_embed_1": tir.TensorSpec((1, text_sequence_length, config.hidden_size)),
        "deepstack_visual_embed_2": tir.TensorSpec((1, text_sequence_length, config.hidden_size)),
    }
    graph = tir.GraphBuilder(inputs)
    (
        text_embeds,
        pixel_patches,
        timestep_frequency,
        position_cos,
        position_sin,
        attention_mask,
        ds0,
        ds1,
        ds2,
    ) = graph.inputs
    hidden, cos, sin = graph.call(
        entry,
        text_embeds,
        pixel_patches,
        timestep_frequency,
        position_cos,
        position_sin,
        outputs=3,
    )
    for layer_stage, ds_embed in zip(head_layers, (ds0, ds1, ds2)):
        hidden = graph.call(layer_stage, hidden, cos, sin, attention_mask, outputs=1)
        hidden = graph.call(inject, hidden, ds_embed, outputs=1)
    with graph.loop(config.num_hidden_layers - 3):
        hidden = graph.call(tail_layers, hidden, cos, sin, attention_mask, outputs=(hidden,))
    x_pred = graph.call(head, hidden, outputs=1)
    program = graph.build({"x_pred": x_pred})
    return builder.finish(
        f"reference_denoiser_t{text_sequence_length}_i{target_image_token_capacity}_r{reference_image_token_capacity}",
        "reference_denoiser",
        program,
        inputs,
        {"x_pred": tir.TensorSpec((1, target_image_token_capacity, config.patch_dim))},
    )
