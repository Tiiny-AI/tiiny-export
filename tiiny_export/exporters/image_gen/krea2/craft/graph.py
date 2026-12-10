"""Graph interface contracts for Krea 2."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .text_encoder import TextConfig, compose_text_encoder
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
    config: TextConfig,
    *,
    context_length: int = 512,
    select_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if context_length < 64 or context_length % 64:
        raise ValueError("context length must be a positive multiple of 64")
    layers = tuple(int(v) for v in select_layers)
    if not layers or tuple(sorted(set(layers))) != layers:
        raise ValueError("select_layers must be strictly increasing 1-based layer indices")
    if layers[0] < 1 or layers[-1] > config.num_hidden_layers:
        raise ValueError("select_layers exceed text encoder num_hidden_layers")

    inputs: dict[str, tir.TensorSpec] = {
        "input_embeds": tir.TensorSpec((1, context_length, config.hidden_size)),
    }
    out_spec = tir.TensorSpec((1, context_length, len(layers), config.hidden_size))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (input_embeds,) = graph.inputs
    text_features = compose_text_encoder(
        builder,
        graph,
        config,
        input_embeds=input_embeds,
        context_length=context_length,
        select_layers=layers,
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
        outputs={"text_features": (text_features, out_spec)},
    )


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    context_length: int = 512,
    rope_extent: tuple[int, int] = (96, 96),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic Krea 2 DiT with ``[text, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Krea 2 requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Krea 2 requires image_token_capacity to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity

    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.num_text_layers, config.text_hidden_dim)),
        "timestep_embedding": tir.TensorSpec((1, 1, config.timestep_embed_dim)),
        "position_ids": tir.TensorSpec((total_tokens, 3), "int32"),
        "encoder_attention_mask": tir.TensorSpec((1, 1, 1, context_length)),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    sample_spec = tir.TensorSpec((1, image_token_capacity, config.in_channels))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        hidden_states,
        encoder_hidden_states,
        timestep_embedding,
        position_ids,
        encoder_attention_mask,
        image_attention_mask,
        active_tokens,
        active_image_tokens,
    ) = graph.inputs
    sample = compose_transformer(
        builder,
        graph,
        config,
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep_embedding=timestep_embedding,
        position_ids=position_ids,
        encoder_attention_mask=encoder_attention_mask,
        image_attention_mask=image_attention_mask,
        active_tokens=active_tokens,
        active_image_tokens=active_image_tokens,
        sample_spec=sample_spec,
        image_token_capacity=image_token_capacity,
        context_length=context_length,
        rope_extent=rope_extent,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        component="transformer",
        inputs=inputs,
        outputs={"sample": (sample, sample_spec)},
    )


def build_vae(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
    height, width = tile_size
    scale = 2 ** (len(config.dim_mult) - 1)
    if min(height, width) <= 0 or height % scale or width % scale:
        raise ValueError("Krea 2 VAE tile dimensions must be positive multiples of 8")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec((1, config.z_dim, 1, height // scale, width // scale)),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (latent_sample,) = graph.inputs
    sample = compose_vae(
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
        outputs={"sample": (sample, tir.TensorSpec((1, config.input_channels, height, width)))},
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_transformer",
    "build_text_encoder",
    "build_vae",
    "finish_graph",
]
