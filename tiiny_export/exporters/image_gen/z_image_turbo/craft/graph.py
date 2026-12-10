"""Graph interface contracts for Z-Image Turbo."""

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
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if context_length < 64 or context_length % 64:
        raise ValueError("context length must be a positive multiple of 64")

    hidden_spec = tir.TensorSpec((1, context_length, config.hidden_size))
    inputs: dict[str, tir.TensorSpec] = {"input_1": hidden_spec}

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (hidden,) = graph.inputs
    logits = compose_text_encoder(
        builder,
        graph,
        config,
        hidden=hidden,
        context_length=context_length,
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
        outputs={"logits": (logits, hidden_spec)},
    )


def build_transformer(
    config: TransformerConfig,
    *,
    image_token_capacity: int = 6144,
    context_length: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    rope_extent: tuple[int, int] = (96, 96),
    apply_fp16_weight_scaling: bool = False,
) -> ComponentGraph:
    """Build single-bucket dynamic Z-Image DiT with ``[caption, image]`` prefix packing."""
    if context_length <= 0 or context_length % 64:
        raise ValueError("dynamic Z-Image requires context_length to be a positive multiple of 64")
    if image_token_capacity <= 0 or image_token_capacity % 64:
        raise ValueError("dynamic Z-Image requires image_token_capacity to be a positive multiple of 64")
    if apply_fp16_weight_scaling and (config.n_refiner_layers != 2 or config.n_layers != 30):
        raise ValueError("Z-Image Base FP16 scaling requires the validated 2 noise, 2 context and 30 joint blocks")
    axis_lengths = (context_length + 2, rope_extent[0], rope_extent[1])
    if any(length > maximum for length, maximum in zip(axis_lengths, config.axes_lens, strict=True)):
        raise ValueError("requested positions exceed native RoPE axis capacities")

    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits

    inputs: dict[str, tir.TensorSpec] = {
        "input": tir.TensorSpec((image_token_capacity, 64)),
        "cap_feats": tir.TensorSpec((context_length, config.cap_feat_dim)),
        "x_position_ids": tir.TensorSpec((image_token_capacity, 3), "int32"),
        "cap_position_ids": tir.TensorSpec((context_length, 3), "int32"),
        "x_attn_mask": tir.TensorSpec((1, 1, 1, image_token_capacity)),
        "cap_attn_mask": tir.TensorSpec((1, 1, 1, context_length)),
        "timestep": tir.TensorSpec((1, 256)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
    }
    predict_spec = tir.TensorSpec((1, image_token_capacity, 64))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        image_tokens,
        cap_feats,
        x_position_ids,
        cap_position_ids,
        x_attn_mask,
        cap_attn_mask,
        timestep,
        active_tokens,
        active_image_tokens,
    ) = graph.inputs
    predict = compose_transformer(
        builder,
        graph,
        config,
        image_tokens=image_tokens,
        cap_feats=cap_feats,
        x_position_ids=x_position_ids,
        cap_position_ids=cap_position_ids,
        x_attn_mask=x_attn_mask,
        cap_attn_mask=cap_attn_mask,
        timestep=timestep,
        active_tokens=active_tokens,
        active_image_tokens=active_image_tokens,
        predict_spec=predict_spec,
        image_token_capacity=image_token_capacity,
        context_length=context_length,
        axis_lengths=axis_lengths,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        apply_fp16_weight_scaling=apply_fp16_weight_scaling,
    )
    return finish_graph(
        builder,
        graph,
        name=f"transformer_ctx{context_length}_dynamic_{image_token_capacity}",
        component="transformer",
        inputs=inputs,
        outputs={"predict": (predict, predict_spec)},
    )


def build_vae(config: VAEConfig, *, tile_size: tuple[int, int] = (512, 512), bits: int = 8) -> ComponentGraph:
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
        name=f"vae_{height}x{width}",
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
