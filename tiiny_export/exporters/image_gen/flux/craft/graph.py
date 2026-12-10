"""Graph interface contracts for Flux.2."""

from __future__ import annotations

from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .text_encoder import TextConfig, compose_text_encoder
from .transformer import TransformerConfig, compose_transformer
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


def build_text_encoder(
    config: TextConfig,
    *,
    context_length: int = 512,
    output_layers: tuple[int, int, int] = (9, 18, 27),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if context_length < 64 or context_length % 64:
        raise ValueError("context length must be a positive multiple of 64")
    if len(output_layers) != 3 or tuple(sorted(output_layers)) != output_layers or len(set(output_layers)) != 3:
        raise ValueError("Flux.2 text encoder requires three strictly increasing 1-based output_layers")
    if output_layers[0] < 1 or output_layers[-1] > config.num_hidden_layers:
        raise ValueError("output_layers exceed text encoder num_hidden_layers")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, context_length, config.hidden_size)),
    }
    out_spec = tir.TensorSpec((1, context_length, len(output_layers) * config.hidden_size))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (inputs_embeds,) = graph.inputs
    stacked = compose_text_encoder(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        context_length=context_length,
        output_layers=output_layers,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"text_encoder_{context_length}",
        component="text_encoder",
        inputs=inputs,
        outputs={"stack_hidden_states": (stacked, out_spec)},
    )


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 11776,
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic Flux.2 DiT with windowed dual-stream and single-stream layers."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Flux.2 requires image_token_capacity to be a positive multiple of 64")
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Flux.2 requires context_length to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity
    img_window = gcd(image_token_capacity, 512)
    joint_window = gcd(total_tokens, 512)

    inputs: dict[str, tir.TensorSpec] = {
        "latent": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "prompt_embeds": tir.TensorSpec((1, context_length, config.joint_attention_dim)),
        "timestep": tir.TensorSpec((1, config.timestep_guidance_channels)),
        "latent_ids": tir.TensorSpec((1, image_token_capacity, 4), "int32"),
        "additive_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    predict_spec = tir.TensorSpec((1, image_token_capacity, config.out_channels))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    latent, prompt_embeds, timestep, latent_ids, additive_mask, active_tokens, active_image_tokens = graph.inputs
    predict = compose_transformer(
        builder,
        graph,
        config,
        latent=latent,
        prompt_embeds=prompt_embeds,
        timestep=timestep,
        latent_ids=latent_ids,
        additive_mask=additive_mask,
        active_tokens=active_tokens,
        active_image_tokens=active_image_tokens,
        predict_spec=predict_spec,
        image_token_capacity=image_token_capacity,
        context_length=context_length,
        img_window=img_window,
        joint_window=joint_window,
        rope_extent=rope_extent,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_dynamic_{image_token_capacity}",
        component="transformer",
        inputs=inputs,
        outputs={"predict": (predict, predict_spec)},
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
        raise ValueError("Flux.2 VAE tile dimensions must be positive multiples of 16")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec(
            (1, config.packed_latent_channels, height // packed_scale, width // packed_scale)
        ),
    }
    output_spec = tir.TensorSpec((1, config.out_channels, height, width))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (latent_sample,) = graph.inputs
    sample = compose_vae_decoder(
        builder,
        graph,
        config,
        latent_sample=latent_sample,
        tile_size=tile_size,
        bits=bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"vae_{width}x{height}",
        component="vae",
        inputs=inputs,
        outputs={"sample": (sample, output_spec)},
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
        raise ValueError("Flux.2 VAE tile dimensions must be positive multiples of 16")

    inputs: dict[str, tir.TensorSpec] = {
        "input": tir.TensorSpec((1, config.in_channels, height, width)),
    }
    output_spec = tir.TensorSpec((1, config.packed_latent_channels, height // packed_scale, width // packed_scale))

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
        outputs={"latent_sample": (latent_sample, output_spec)},
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_transformer",
    "build_text_encoder",
    "build_vae_decoder",
    "build_vae_encoder",
    "finish_graph",
]
