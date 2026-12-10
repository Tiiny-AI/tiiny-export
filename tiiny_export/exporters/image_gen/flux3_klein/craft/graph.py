"""Graph interface contracts for FLUX 3 Image Klein."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from ..specs import RESIDUAL_SCALE, SPLIT_MODE_SLOTS, TEXT_CAPACITY
from .text_encoder import TextConfig, compose_text_encoder
from .transformer import StreamMode, TransformerConfig, compose_joint, compose_output, compose_stream
from .vae import VAEConfig, compose_vae_decoder, compose_vae_encoder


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


def _validate_capacity(tokens: int, residual_scale: float) -> None:
    if type(tokens) is not int or tokens <= 0 or tokens % 64:
        raise ValueError("dynamic token capacity must be a positive multiple of 64")
    if residual_scale <= 0:
        raise ValueError("residual_scale must be positive")


def build_text_encoder(
    config: TextConfig,
    *,
    sequence_length: int = TEXT_CAPACITY,
    residual_scale: float = RESIDUAL_SCALE,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if type(sequence_length) is not int or sequence_length <= 0 or sequence_length % 64 or residual_scale <= 0:
        raise ValueError("text capacity must be positive, 64-aligned and divisible by the prefill window")

    width = config.hidden_size
    dim = config.head_dim
    hidden_spec = tir.TensorSpec((1, sequence_length, width))
    rope_spec = tir.TensorSpec((1, 1, sequence_length, dim))
    cache_spec = tir.TensorSpec((1, config.num_key_value_heads, sequence_length, dim))
    inputs: dict[str, tir.TensorSpec] = {
        "input_embeds": hidden_spec,
        "rope_cos": rope_spec,
        "rope_sin": rope_spec,
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, sequence_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "key_cache": cache_spec,
        "value_cache": cache_spec,
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    input_embeds, rope_cos, rope_sin, attention_mask, active_tokens, key_cache, value_cache = graph.inputs
    projected = compose_text_encoder(
        builder,
        graph,
        config,
        input_embeds=input_embeds,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        key_cache=key_cache,
        value_cache=value_cache,
        sequence_length=sequence_length,
        residual_scale=residual_scale,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"text_encoder_chunked_{sequence_length}",
        component="text_encoder",
        inputs=inputs,
        outputs={"projected_text": (projected, tir.TensorSpec((1, sequence_length, config.projected_dim)))},
    )


def build_stream(
    config: TransformerConfig,
    *,
    mode: StreamMode,
    tokens: int,
    bits: int = 8,
    residual_scale: float = RESIDUAL_SCALE,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    _validate_capacity(tokens, residual_scale)
    component = f"transformer_{mode}_stream"
    in_dim = (
        config.hidden
        if mode == "text"
        else (config.in_channels_image if mode == "image" else config.in_channels_reference)
    )
    inputs: dict[str, tir.TensorSpec] = {
        "tokens": tir.TensorSpec((1, tokens, in_dim)),
        "timestep_frequency": tir.TensorSpec((3, config.timestep_channels)),
        "rope_cos": tir.TensorSpec((1, tokens, 1, config.head_dim)),
        "rope_sin": tir.TensorSpec((1, tokens, 1, config.head_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    token_states, timestep_frequency, rope_cos, rope_sin, attention_mask, active_tokens = graph.inputs
    hidden, shift, scale, gate, vec = compose_stream(
        builder,
        graph,
        config,
        mode=mode,
        tokens=tokens,
        token_states=token_states,
        timestep_frequency=timestep_frequency,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        residual_scale=residual_scale,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    vec_spec = tir.TensorSpec((1, 1, config.hidden))
    return finish_graph(
        builder,
        graph,
        name=f"{component}_dynamic_{tokens}",
        component=component,
        inputs=inputs,
        outputs={
            "hidden_states": (hidden, tir.TensorSpec((1, tokens, config.hidden))),
            "shift": (shift, vec_spec),
            "scale": (scale, vec_spec),
            "gate": (gate, vec_spec),
            "time_vector": (vec, vec_spec),
        },
    )


def build_joint(
    config: TransformerConfig,
    *,
    tokens: int,
    bits: int = 8,
    residual_scale: float = RESIDUAL_SCALE,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    _validate_capacity(tokens, residual_scale)
    rope_spec = tir.TensorSpec((1, tokens, 1, config.head_dim))
    mod_spec = tir.TensorSpec((1, SPLIT_MODE_SLOTS, config.hidden))
    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((1, tokens, config.hidden)),
        "rope_cos": rope_spec,
        "rope_sin": rope_spec,
        "attention_mask": tir.TensorSpec((1, 1, 1, tokens)),
        "mode_selector": tir.TensorSpec((1, tokens, SPLIT_MODE_SLOTS)),
        "shift": mod_spec,
        "scale": mod_spec,
        "gate": mod_spec,
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"mode_selector": "4W32C"})
    hidden_states, rope_cos, rope_sin, attention_mask, mode_selector, shift, scale, gate, active_tokens = graph.inputs
    hidden = compose_joint(
        builder,
        graph,
        config,
        tokens=tokens,
        hidden_states=hidden_states,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        mode_selector=mode_selector,
        shift=shift,
        scale=scale,
        gate=gate,
        active_tokens=active_tokens,
        residual_scale=residual_scale,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_joint_dynamic_{tokens}",
        component="transformer_joint",
        inputs=inputs,
        outputs={"hidden_states_out": (hidden, inputs["hidden_states"])},
    )


def build_output(
    config: TransformerConfig,
    *,
    tokens: int,
    bits: int = 8,
    residual_scale: float = RESIDUAL_SCALE,
) -> ComponentGraph:
    _validate_capacity(tokens, residual_scale)
    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((1, tokens, config.hidden)),
        "time_vector": tir.TensorSpec((1, 1, config.hidden)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    velocity_spec = tir.TensorSpec((1, tokens, config.out_channels))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    hidden_states, time_vector, active_tokens = graph.inputs
    velocity = compose_output(
        builder,
        graph,
        config,
        tokens=tokens,
        hidden_states=hidden_states,
        time_vector=time_vector,
        active_tokens=active_tokens,
        velocity_spec=velocity_spec,
        residual_scale=residual_scale,
        bits=bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_output_dynamic_{tokens}",
        component="transformer_output",
        inputs=inputs,
        outputs={"velocity": (velocity, velocity_spec)},
    )


def build_vae_decoder(
    config: VAEConfig,
    *,
    tile_size: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    height, width = tile_size
    packed_scale = config.spatial_scale * 2
    if min(height, width) <= 0 or height % packed_scale or width % packed_scale:
        raise ValueError("FLUX 3 VAE tile dimensions must be positive multiples of 16")
    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec(
            (1, config.packed_latent_channels, height // packed_scale, width // packed_scale)
        ),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (latent,) = graph.inputs
    sample = compose_vae_decoder(
        builder,
        graph,
        config,
        latent_sample=latent,
        tile_size=tile_size,
        bits=bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"vae_decoder_{width}x{height}",
        component="vae_decoder",
        inputs=inputs,
        outputs={"sample": (sample, tir.TensorSpec((1, config.out_channels, height, width)))},
    )


def build_vae_encoder(
    config: VAEConfig,
    *,
    tile_size: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    height, width = tile_size
    packed_scale = config.spatial_scale * 2
    if min(height, width) <= 0 or height % packed_scale or width % packed_scale:
        raise ValueError("FLUX 3 VAE tile dimensions must be positive multiples of 16")
    inputs: dict[str, tir.TensorSpec] = {
        "image": tir.TensorSpec((1, config.in_channels, height, width)),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (image,) = graph.inputs
    latent_sample = compose_vae_encoder(builder, graph, config, image=image, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=f"vae_encoder_{width}x{height}",
        component="vae_encoder",
        inputs=inputs,
        outputs={
            "latent_sample": (
                latent_sample,
                tir.TensorSpec((1, config.packed_latent_channels, height // packed_scale, width // packed_scale)),
            )
        },
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_joint",
    "build_output",
    "build_stream",
    "build_text_encoder",
    "build_vae_decoder",
    "build_vae_encoder",
    "finish_graph",
]
