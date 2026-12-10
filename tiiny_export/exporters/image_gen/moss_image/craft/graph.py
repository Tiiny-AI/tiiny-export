"""Graph interface contracts for MOSS Image Base/SFT."""

from __future__ import annotations

from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .text_encoder import TextConfig, TextProjectionConfig, compose_text_encoder
from .transformer import TransformerConfig, compose_transformer
from .vae import VAEConfig, compose_vae


def finish_graph(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    *,
    name: str,
    component: str,
    inputs: dict[str, tir.TensorSpec],
    outputs: dict[str, tuple[tir.TensorHandle, tir.TensorSpec]],
) -> ComponentGraph:
    """Build a program and attach port specs from one single-source output mapping."""
    forward = graph.build({port: handle for port, (handle, _) in outputs.items()})
    output_specs = {port: spec for port, (_, spec) in outputs.items()}
    return builder.finish(name, component, forward, inputs, output_specs)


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
        **{f"past_recurrent_state_{i}": state_spec for i in range(len(linear_indices))},
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, attention_mask, linear_attn_mask, cos, sin, *states = graph.inputs
    projected = compose_text_encoder(
        builder,
        graph,
        text_config,
        proj_config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        linear_attn_mask=linear_attn_mask,
        cos=cos,
        sin=sin,
        states=tuple(states),
        text_length=text_length,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"text_encoder_{text_length}",
        component="text_encoder",
        inputs=inputs,
        outputs={"text_tokens": (projected, tir.TensorSpec((1, text_length, proj_config.dim)))},
    )


def build_transformer(
    config: TransformerConfig,
    *,
    joint_length: int = 8192,
    max_text_length: int = 1024,
    rope_extent: tuple[int, int] = (96, 96),
    skip_layer: int | None = None,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic MOSS Image DiT with active-prefix windowed QKV/FFN."""
    if joint_length <= 0 or joint_length % 64:
        raise ValueError("dynamic MOSS Image transformer requires joint_length to be a positive multiple of 64")
    if skip_layer is not None and not 0 <= skip_layer < config.num_layers:
        raise ValueError(f"skip_layer must be in [0, {config.num_layers})")
    layer_indices = tuple(i for i in range(config.num_layers) if i != skip_layer)
    component_name = "transformer" if skip_layer is None else "transformer_uncond"
    suffix = "" if skip_layer is None else f"_skip{skip_layer}"
    pw = gcd(joint_length, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits

    inputs: dict[str, tir.TensorSpec] = {
        "image_latents": tir.TensorSpec((1, joint_length, config.latent_channels)),
        "text_tokens": tir.TensorSpec((1, joint_length, config.dim)),
        "image_mask": tir.TensorSpec((1, joint_length, 1)),
        "position_ids": tir.TensorSpec((joint_length, 4), "int32"),
        "time_features": tir.TensorSpec((1, config.freq_dim)),
        "joint_attention_mask": tir.TensorSpec((1, 1, 1, joint_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    velocity_spec = tir.TensorSpec((1, joint_length, config.latent_channels))

    builder = GraphBuilder(bits)
    image_mask_layout = "128W" if pw % 128 == 0 else "64W"
    graph = tir.GraphBuilder(inputs, input_layouts={"image_mask": image_mask_layout})
    (
        image_latents,
        text_tokens,
        image_mask,
        position_ids,
        time_features,
        joint_attention_mask,
        active_tokens,
    ) = graph.inputs
    velocity_tokens = compose_transformer(
        builder,
        graph,
        config,
        image_latents=image_latents,
        text_tokens=text_tokens,
        image_mask=image_mask,
        position_ids=position_ids,
        time_features=time_features,
        joint_attention_mask=joint_attention_mask,
        active_tokens=active_tokens,
        velocity_spec=velocity_spec,
        joint_length=joint_length,
        max_text_length=max_text_length,
        rope_extent=rope_extent,
        layer_indices=layer_indices,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_joint_{joint_length}{suffix}",
        component=component_name,
        inputs=inputs,
        outputs={"velocity_tokens": (velocity_tokens, velocity_spec)},
    )


def build_vae(
    config: VAEConfig,
    *,
    tile_size: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    height, width = tile_size
    packed_scale = config.spatial_scale * 2
    if min(height, width) <= 0 or height % packed_scale or width % packed_scale:
        raise ValueError("MOSS Image VAE tile dimensions must be positive multiples of 16")

    inputs: dict[str, tir.TensorSpec] = {
        "latents": tir.TensorSpec((1, config.packed_latent_channels, height // packed_scale, width // packed_scale)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (latents,) = graph.inputs
    sample = compose_vae(builder, graph, config, latents=latents, tile_size=tile_size, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=f"vae_{width}x{height}",
        component="vae",
        inputs=inputs,
        outputs={"sample": (sample, tir.TensorSpec((1, config.out_channels, height, width)))},
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_transformer",
    "build_text_encoder",
    "build_vae",
    "finish_graph",
]
