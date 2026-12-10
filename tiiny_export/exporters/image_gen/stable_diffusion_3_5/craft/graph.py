"""Graph interface contracts for Stable Diffusion 3.5."""

from __future__ import annotations

from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .clip import CLIPConfig, compose_clip
from .t5 import T5Config, compose_t5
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


def build_clip(
    config: CLIPConfig,
    *,
    component: str,
    sequence_length: int = 77,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or sequence_length > config.max_position_embeddings:
        raise ValueError("CLIP sequence_length must be within max_position_embeddings")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "pooling_mask": tir.TensorSpec((1, sequence_length, 1)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, pooling_mask = graph.inputs
    penultimate, pooled = compose_clip(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        pooling_mask=pooling_mask,
        sequence_length=sequence_length,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"{component}_seq{sequence_length}",
        component=component,
        inputs=inputs,
        outputs={
            "prompt_embeds": (penultimate, tir.TensorSpec((1, sequence_length, config.hidden_size))),
            "pooled_prompt_embeds": (pooled, tir.TensorSpec((1, config.projection_dim))),
        },
    )


def build_t5(
    config: T5Config,
    *,
    sequence_length: int = 256,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0:
        raise ValueError("T5 sequence_length must be positive")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.d_model)),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (inputs_embeds,) = graph.inputs
    hidden_states = compose_t5(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        sequence_length=sequence_length,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"t5_seq{sequence_length}",
        component="t5",
        inputs=inputs,
        outputs={"hidden_states": (hidden_states, tir.TensorSpec((1, sequence_length, config.d_model)))},
    )


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    text_sequence_length: int = 333,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic SD3.5 MMDiT with ``[text, image]`` active-prefix packing."""
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic SD3.5 requires image_token_capacity to be a positive multiple of 64")
    if text_sequence_length <= 0:
        raise ValueError("dynamic SD3.5 requires positive text_sequence_length")
    padded_text_length = ceil_multiple(text_sequence_length, 256)
    total_tokens = padded_text_length + image_token_capacity
    img_window = gcd(image_token_capacity, 512)
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits

    inputs: dict[str, tir.TensorSpec] = {
        "latent_patches": tir.TensorSpec((1, image_token_capacity, config.patch_input_dim)),
        "prompt_embeds": tir.TensorSpec((1, text_sequence_length, config.joint_attention_dim)),
        "pooled_prompt_embeds": tir.TensorSpec((1, config.pooled_projection_dim)),
        "timestep_proj": tir.TensorSpec((1, config.timestep_projection_dim)),
        "position_embedding": tir.TensorSpec((1, image_token_capacity, config.hidden_size)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_tokens)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    out_spec = tir.TensorSpec((1, image_token_capacity, config.patch_output_dim))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        latent_patches,
        prompt_embeds,
        pooled_prompt_embeds,
        timestep_proj,
        position_embedding,
        attention_mask,
        active_tokens,
        active_image_tokens,
    ) = graph.inputs
    out_buf = compose_transformer(
        builder,
        graph,
        config,
        latent_patches=latent_patches,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        timestep_proj=timestep_proj,
        position_embedding=position_embedding,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        active_image_tokens=active_image_tokens,
        out_spec=out_spec,
        image_token_capacity=image_token_capacity,
        text_sequence_length=text_sequence_length,
        padded_text_length=padded_text_length,
        img_window=img_window,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_dynamic_{image_token_capacity}_text{text_sequence_length}",
        component="transformer",
        inputs=inputs,
        outputs={"noise_prediction_patches": (out_buf, out_spec)},
    )


def build_vae(
    config: VAEConfig,
    *,
    tile_size: tuple[int, int] = (512, 512),
    bits: int = 8,
) -> ComponentGraph:
    height, width = tile_size
    scale = 2 ** (len(config.block_out_channels) - 1)
    if min(height, width) <= 0 or height % (2 * scale) or width % (2 * scale):
        raise ValueError("VAE tile dimensions must be positive multiples of twice the decoder scale")

    inputs: dict[str, tir.TensorSpec] = {
        "latent_sample": tir.TensorSpec((1, config.latent_channels, height // scale, width // scale)),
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
    "build_clip",
    "build_transformer",
    "build_t5",
    "build_vae",
    "finish_graph",
]
