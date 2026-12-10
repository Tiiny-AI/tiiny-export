"""Graph interface contracts and boundaries for ERNIE Image."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_craft import ProgramDefinition, define
from tiiny_export.exporters.common.craft import kv_cache_ports, shared_length_ports
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .text_encoder import ErnieTextModel, TextConfig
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
    input_sequence_length: int = 256,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ProgramDefinition:
    if context_length < 64 or context_length % 64:
        raise ValueError("context_length must be a positive multiple of 64")
    if input_sequence_length < 1 or input_sequence_length > context_length:
        raise ValueError("input_sequence_length must be in [1, context_length]")
    model = ErnieTextModel(
        config,
        sequence_length=input_sequence_length,
        context_length=context_length,
        attention_bits=bits if attention_bits is None else attention_bits,
        ffn_bits=bits if ffn_bits is None else ffn_bits,
    )
    hidden_spec = tir.TensorSpec((1, input_sequence_length, config.hidden_size))
    cache_shape = (1, config.num_key_value_heads, context_length, config.head_dim)
    layer_ports = tuple(kv_cache_ports(cache_shape, cache_hmfp=False) for _ in model.layers)
    return define(model, hidden_spec, layer_ports, shared_length_ports())


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    max_position_size: tuple[int, int] = (1536, 1536),
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    qkv_window: int | None = None,
    post_window: int | None = None,
    attention_tiles: tuple[int, int] | None = None,
    head_tile: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic ERNIE Image DiT with ``[text, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic ERNIE Image requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic ERNIE Image requires image_token_capacity to be a positive multiple of 64")
    total_tokens = context_length + image_token_capacity

    inputs: dict[str, tir.TensorSpec] = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.in_channels)),
        "text_bth": tir.TensorSpec((1, context_length, config.text_in_dim)),
        "time_proj": tir.TensorSpec((1, config.hidden_size)),
        "position_ids": tir.TensorSpec((1, total_tokens, 3), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    output_spec = tir.TensorSpec((1, image_token_capacity, config.out_channels))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        image_tokens,
        text_bth,
        time_proj,
        position_ids,
        attention_mask,
        active_tokens,
        active_image_tokens,
    ) = graph.inputs
    output_sample = compose_transformer(
        builder,
        graph,
        config,
        image_tokens=image_tokens,
        text_bth=text_bth,
        time_proj=time_proj,
        position_ids=position_ids,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        active_image_tokens=active_image_tokens,
        output_spec=output_spec,
        image_token_capacity=image_token_capacity,
        max_position_size=max_position_size,
        context_length=context_length,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        qkv_window=qkv_window,
        post_window=post_window,
        attention_tiles=attention_tiles,
        head_tile=head_tile,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        component="transformer",
        inputs=inputs,
        outputs={"output_sample": (output_sample, output_spec)},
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
        raise ValueError("ERNIE Image VAE tile dimensions must be positive multiples of 16")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec(
            (1, config.packed_latent_channels, height // packed_scale, width // packed_scale)
        ),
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
