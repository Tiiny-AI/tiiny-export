"""Graph interface contracts for Anima text encoder, dynamic transformer, and VAE."""

from __future__ import annotations

from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .text_encoder import AdapterConfig, TextConfig, compose_text_encoder
from .transformer import DEFAULT_STREAM_SCALE, TransformerConfig, compose_transformer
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
    adapter_config: AdapterConfig,
    *,
    context_length: int = 512,
    input_sequence_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if min(context_length, input_sequence_length) < 64 or context_length % 64 or input_sequence_length % 64:
        raise ValueError("context_length and input_sequence_length must be positive multiples of 64")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, input_sequence_length, text_config.hidden_size)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "t5xxl_embeds": tir.TensorSpec((1, context_length, adapter_config.adapter_dim)),
        "t5xxl_weights": tir.TensorSpec((1, context_length, 1)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, past_seq_length, _current_input_length, t5xxl_embeds, t5xxl_weights = graph.inputs
    encoder_hidden_states = compose_text_encoder(
        builder,
        graph,
        text_config,
        adapter_config,
        inputs_embeds=inputs_embeds,
        past_seq_length=past_seq_length,
        t5xxl_embeds=t5xxl_embeds,
        t5xxl_weights=t5xxl_weights,
        context_length=context_length,
        input_sequence_length=input_sequence_length,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"text_encoder_{context_length}_{input_sequence_length}",
        component="text_encoder",
        inputs=inputs,
        outputs={
            "encoder_hidden_states": (
                encoder_hidden_states,
                tir.TensorSpec((1, context_length, adapter_config.adapter_dim)),
            )
        },
    )


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    max_position_size: tuple[int, int] = (1536, 1536),
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    stream_scale: float = DEFAULT_STREAM_SCALE,
) -> ComponentGraph:
    """Build single-bucket dynamic Anima Cosmos DiT with active-prefix windowed blocks."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Anima requires image_token_capacity to be a positive multiple of 64")
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Anima requires context_length to be a positive multiple of 64")
    window = gcd(image_token_capacity, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits

    inputs: dict[str, tir.TensorSpec] = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.patch_in_dim)),
        "encoder_hidden_states": tir.TensorSpec((1, context_length, config.text_embed_dim)),
        "timesteps_proj": tir.TensorSpec((1, 1, config.hidden_size)),
        "image_position_ids": tir.TensorSpec((1, image_token_capacity, 3), "int32"),
        "image_attention_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    output_spec = tir.TensorSpec((1, image_token_capacity, config.patch_out_dim))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        image_tokens_in,
        encoder_hidden_states,
        timesteps_proj,
        image_position_ids,
        image_attention_mask,
        active_tokens,
    ) = graph.inputs
    output_sample = compose_transformer(
        builder,
        graph,
        config,
        image_tokens=image_tokens_in,
        encoder_hidden_states=encoder_hidden_states,
        timesteps_proj=timesteps_proj,
        image_position_ids=image_position_ids,
        image_attention_mask=image_attention_mask,
        active_tokens=active_tokens,
        output_spec=output_spec,
        image_token_capacity=image_token_capacity,
        max_position_size=max_position_size,
        context_length=context_length,
        window=window,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        stream_scale=stream_scale,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        component="transformer",
        inputs=inputs,
        outputs={"output_sample": (output_sample, output_spec)},
    )


def build_vae(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
    height, width = tile_size
    scale = 2 ** (len(config.dim_mult) - 1)
    if min(height, width) <= 0 or height % scale or width % scale:
        raise ValueError("Anima VAE tile dimensions must be positive multiples of 8")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec((1, config.z_dim, 1, height // scale, width // scale)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (lat,) = graph.inputs
    sample = compose_vae(builder, graph, config, latent_sample=lat, tile_size=tile_size, bits=bits)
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
