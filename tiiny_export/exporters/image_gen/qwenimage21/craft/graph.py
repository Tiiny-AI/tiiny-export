"""Graph interface contracts and cache layout checks for Qwen-Image 2.1."""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from ..specs import DIT_PREFIX_CAPACITY, DIT_TARGET_CAPACITY, DIT_WINDOW_TOKENS
from .dynamic_target import compose_dynamic_target
from .text_encoder import TextConfig, compose_text_encoder
from .transformer import TransformerConfig, compose_prefix_image, compose_prefix_text
from .vae import VAEConfig, compose_vae_decoder, compose_vae_encoder
from .vision import VisionConfig, compose_vision


CACHE_PORT_FORMAT = "model_layers_{global_layer}_self_attn_{field_initial}cache_input"


def validate_cache_layouts(compiled: Sequence[tir.CompiledGraph]) -> None:
    """Shared cache aliases must also denote identical physical device buffers."""
    tir.check_port_layout_compatible(compiled, predicate=lambda port: "cache_input" in port["name"])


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


def build_vision(
    config: VisionConfig,
    *,
    grid: tuple[int, int] = (68, 64),
    max_grid_hw: int = 128,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    height, width = grid
    if min(height, width) < 1 or height % 2 or width % 2 or max(height, width) > max_grid_hw:
        raise ValueError("vision grids must be positive, 2x2 merge aligned, and fit the rotary tables")
    length = height * width

    patch_elements = config.in_channels * config.temporal_patch_size * config.patch_size**2
    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((length, patch_elements)),
        "pos_indices": tir.TensorSpec((4, length), "int32"),
        "pos_weights": tir.TensorSpec((4, length)),
        "rotary_pos_ids": tir.TensorSpec((length, 2), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, 1, length)),
        "valid_patch_mask": tir.TensorSpec((length, 1)),
    }
    output_spec = tir.TensorSpec((length // 4, config.out_hidden_size))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    h_in, pos_indices, pos_weights, rotary_pos_ids, attention_mask, valid_patch_mask = graph.inputs
    pooler_output, ds0, ds1, ds2 = compose_vision(
        builder,
        graph,
        config,
        hidden_states=h_in,
        pos_indices=pos_indices,
        pos_weights=pos_weights,
        rotary_pos_ids=rotary_pos_ids,
        attention_mask=attention_mask,
        valid_patch_mask=valid_patch_mask,
        length=length,
        max_grid_hw=max_grid_hw,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"vision_{width}x{height}",
        component="vision",
        inputs=inputs,
        outputs={
            "pooler_output": (pooler_output, output_spec),
            "deepstack_features_0": (ds0, output_spec),
            "deepstack_features_1": (ds1, output_spec),
            "deepstack_features_2": (ds2, output_spec),
        },
    )


def build_text_encoder(
    config: TextConfig,
    transformer: TransformerConfig,
    *,
    length: int = 512,
    cache_capacity: int = 8192,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if length < 64 or length % 64 or cache_capacity < length or cache_capacity % 64:
        raise ValueError("text chunk and cache must be 64-aligned")

    hidden = tir.TensorSpec((1, length, config.hidden_size))
    position = tir.TensorSpec((length,), "int32")
    scalar = tir.TensorSpec((1,), "int32")

    inputs: dict[str, tir.TensorSpec] = {
        "input_embeds": hidden,
        "time_position_ids": position,
        "height_position_ids": position,
        "width_position_ids": position,
        "deepstack_visual_embed_0": hidden,
        "deepstack_visual_embed_1": hidden,
        "deepstack_visual_embed_2": hidden,
        "past_seq_length": scalar,
        "current_input_length": scalar,
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    h, t_ids, h_ids, w_ids, ds0, ds1, ds2, past_seq_length, current_input_length = graph.inputs
    projected = compose_text_encoder(
        builder,
        graph,
        config,
        transformer,
        input_embeds=h,
        time_position_ids=t_ids,
        height_position_ids=h_ids,
        width_position_ids=w_ids,
        deepstack_visual_embeds=(ds0, ds1, ds2),
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        length=length,
        cache_capacity=cache_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"text_encoder_{length}",
        component="text_encoder",
        inputs=inputs,
        outputs={"projected_encoder_hidden_states": (projected, tir.TensorSpec((1, length, transformer.hidden_size)))},
    )


def build_prefix_text(
    config: TransformerConfig,
    *,
    length: int = 512,
    prefix_capacity: int = DIT_PREFIX_CAPACITY,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if length < 1 or length % 64 or prefix_capacity < length or prefix_capacity % 64:
        raise ValueError("DiT bucket and prefix capacity must be 64-aligned, and prefix must cover one bucket")

    inputs: dict[str, tir.TensorSpec] = {
        "token_states": tir.TensorSpec((1, length, config.hidden_size)),
        "timestep_frequency": tir.TensorSpec((2, 256)),
        "rope_cos": tir.TensorSpec((1, length, 1, config.attention_head_dim)),
        "rope_sin": tir.TensorSpec((1, length, 1, config.attention_head_dim)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    token_states, timestep_frequency, rope_cos, rope_sin, past_seq_length, current_input_length = graph.inputs
    prefix_state = compose_prefix_text(
        builder,
        graph,
        config,
        token_states=token_states,
        timestep_frequency=timestep_frequency,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        length=length,
        prefix_capacity=prefix_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_prefix_text_{length}",
        component="transformer_prefix_text",
        inputs=inputs,
        outputs={"prefix_state": (prefix_state, tir.TensorSpec((1, 1, config.hidden_size)))},
    )


def build_prefix_image(
    config: TransformerConfig,
    *,
    length: int = 4352,
    prefix_capacity: int = DIT_PREFIX_CAPACITY,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if length < 1 or length % 64 or prefix_capacity < length or prefix_capacity % 64:
        raise ValueError("DiT bucket and prefix capacity must be 64-aligned, and prefix must cover one bucket")

    inputs: dict[str, tir.TensorSpec] = {
        "token_states": tir.TensorSpec((1, length, config.in_channels)),
        "timestep_frequency": tir.TensorSpec((2, 256)),
        "rope_cos": tir.TensorSpec((1, length, 1, config.attention_head_dim)),
        "rope_sin": tir.TensorSpec((1, length, 1, config.attention_head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, prefix_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    (
        token_states,
        timestep_frequency,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
    ) = graph.inputs
    prefix_state = compose_prefix_image(
        builder,
        graph,
        config,
        token_states=token_states,
        timestep_frequency=timestep_frequency,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        length=length,
        prefix_capacity=prefix_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_prefix_image_{length}",
        component="transformer_prefix_image",
        inputs=inputs,
        outputs={"prefix_state": (prefix_state, tir.TensorSpec((1, 1, config.hidden_size)))},
    )


def build_dynamic_target(
    config: TransformerConfig,
    *,
    length: int = DIT_TARGET_CAPACITY,
    prefix_capacity: int = DIT_PREFIX_CAPACITY,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic Qwen-Image 2.1 target graph with windowed QKV/FFN."""
    if length < 1 or length % 64 or prefix_capacity < 1 or prefix_capacity % 64:
        raise ValueError("DiT bucket and prefix capacity must be positive and 64-aligned")
    window = gcd(length, DIT_WINDOW_TOKENS)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    head_dim = config.attention_head_dim

    inputs: dict[str, tir.TensorSpec] = {
        "latents": tir.TensorSpec((1, length, config.in_channels)),
        "timestep_frequency": tir.TensorSpec((2, 256)),
        "rope_cos": tir.TensorSpec((1, length, 1, head_dim)),
        "rope_sin": tir.TensorSpec((1, length, 1, head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, prefix_capacity + length)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    sample_spec = tir.TensorSpec((1, length, config.out_channels))

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    (
        latents,
        timestep_frequency,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        active_tokens,
    ) = graph.inputs
    sample = compose_dynamic_target(
        builder,
        graph,
        config,
        latents=latents,
        timestep_frequency=timestep_frequency,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        active_tokens=active_tokens,
        sample_spec=sample_spec,
        length=length,
        prefix_capacity=prefix_capacity,
        window=window,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_target_image_{length}",
        component="transformer_target_image",
        inputs=inputs,
        outputs={"sample": (sample, sample_spec)},
    )


def build_vae_encoder(
    config: VAEConfig,
    *,
    tile: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    if min(tile) < 16 or any(x % 16 for x in tile) or (tile[0] // 16 * (tile[1] // 16)) % 64:
        raise ValueError("VAE tiles require multiples of 16 and a latent area divisible by 64")

    inputs: dict[str, tir.TensorSpec] = {
        "image": tir.TensorSpec((1, config.in_channels, *tile)),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (img,) = graph.inputs
    latent_sample = compose_vae_encoder(builder, graph, config, image=img, tile=tile, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=f"vae_encoder_{tile[1]}x{tile[0]}",
        component="vae_encoder",
        inputs=inputs,
        outputs={"latent_sample": (latent_sample, tir.TensorSpec((1, config.z_dim, tile[0] // 16, tile[1] // 16)))},
    )


def build_vae_decoder(
    config: VAEConfig,
    *,
    tile: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    if min(tile) < 16 or any(x % 16 for x in tile) or (tile[0] // 16 * (tile[1] // 16)) % 64:
        raise ValueError("VAE tiles require multiples of 16 and a latent area divisible by 64")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec((1, config.z_dim, 1, tile[0] // 16, tile[1] // 16)),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (lat,) = graph.inputs
    sample = compose_vae_decoder(builder, graph, config, latent_sample=lat, tile=tile, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=f"vae_decoder_{tile[1]}x{tile[0]}",
        component="vae_decoder",
        inputs=inputs,
        outputs={"sample": (sample, tir.TensorSpec((1, config.out_channels, *tile)))},
    )


__all__ = [
    "CACHE_PORT_FORMAT",
    "ComponentGraph",
    "GraphBuilder",
    "build_dynamic_target",
    "build_prefix_image",
    "build_prefix_text",
    "build_text_encoder",
    "build_vae_decoder",
    "build_vae_encoder",
    "build_vision",
    "finish_graph",
    "validate_cache_layouts",
]
