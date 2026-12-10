"""Graph interface contracts and builders for MiniMax H3 Image."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .denoiser import compose_denoiser
from .dit import DiTConfig, compose_image_projection
from .text_encoder import TextConfig, compose_text_encoder
from .vae import VAEConfig, compose_vae_decode, compose_vae_encode
from .vision_encoder import VisionConfig, compose_vision_encoder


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


def build_vision_encoder(
    config: VisionConfig,
    *,
    patch_sequence_length: int = 6144,
    window: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    kv_precision: str = "float16",
    name: str | None = None,
) -> ComponentGraph:
    capacity = patch_sequence_length
    if type(window) is not int or window <= 0 or window % (64 * config.merge_area):
        raise ValueError("vision window must contain a multiple of 64 complete merge groups")
    if type(capacity) is not int or capacity <= 0 or capacity % window:
        raise ValueError("vision capacity must be a positive multiple of the window")
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    dim = config.padded_head_dim

    inputs: dict[str, tir.TensorSpec] = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "pos_indices": tir.TensorSpec((capacity * 4,), "int32"),
        "pos_weights": tir.TensorSpec((capacity * 4,)),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    output_spec = tir.TensorSpec((capacity // config.merge_area, config.out_hidden_size))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    (
        pixel_values,
        pos_indices,
        pos_weights,
        rope_cos,
        rope_sin,
        attention_mask,
        valid_patch_mask,
        active_patches,
    ) = graph.inputs
    image_embeds, ds0, ds1, ds2 = compose_vision_encoder(
        builder,
        graph,
        config,
        pixel_values=pixel_values,
        pos_indices=pos_indices,
        pos_weights=pos_weights,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        valid_patch_mask=valid_patch_mask,
        active_patches=active_patches,
        output_spec=output_spec,
        patch_sequence_length=capacity,
        window=window,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        kv_precision=kv_precision,
    )
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_dynamic_vision_p{capacity}",
        component="vision_encoder",
        inputs=inputs,
        outputs={
            "image_embeds": (image_embeds, output_spec),
            "deepstack_0": (ds0, output_spec),
            "deepstack_1": (ds1, output_spec),
            "deepstack_2": (ds2, output_spec),
        },
    )


def build_text_encoder(
    config: TextConfig,
    *,
    sequence_length: int,
    window: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    refiner_bits: int = 8,
    cache_hmfp8: bool = True,
    layer_range: tuple[int, int] | None = None,
    component: str = "text_encoder",
    name: str | None = None,
) -> ComponentGraph:
    """Keep all token outputs; callers retain two writable temporary KV buffers.

    Only the active prefix of the output is defined. Cache contents need not be
    cleared between layers or requests: every layer restarts with past=0.
    Packed K uses D, V uses S. Window starts are 64-aligned and only the last
    window is partial, so no persistent FP16 V tail is needed.
    """
    capacity = sequence_length
    if window not in (512, 1024) or type(capacity) is not int or capacity <= 0 or capacity % 1024:
        raise ValueError("text capacity must be a positive multiple of 1024; window must be 512 or 1024")
    start, end = (0, config.num_export_layers) if layer_range is None else layer_range
    if not 0 <= start < end <= config.num_export_layers or (start == 0 and end < 3) or 0 < start < 3:
        raise ValueError("text chunks must contain complete DeepStack injection and valid layer ranges")
    if refiner_bits not in (4, 8):
        raise ValueError("refiner_bits must be 4 or 8")
    if type(cache_hmfp8) is not bool:
        raise ValueError("cache_hmfp8 must be a bool")

    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, dim = config.hidden_size, config.head_dim
    shape = (1, capacity, width)
    cache_shape = (1, config.num_key_value_heads, capacity, dim)
    final = end == config.num_export_layers

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec(shape),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "key_cache": (
            tir.TensorSpec(cache_shape, "int8", packing=tir.Hmfp8Packing(axis=3))
            if cache_hmfp8
            else tir.TensorSpec(cache_shape)
        ),
        "value_cache": (
            tir.TensorSpec(cache_shape, "int8", packing=tir.Hmfp8Packing(axis=2))
            if cache_hmfp8
            else tir.TensorSpec(cache_shape)
        ),
    }
    layouts: dict[str, str] = {"rope_cos": "4W32C", "rope_sin": "4W32C"}
    if start == 0:
        inputs["deepstack_0"] = tir.TensorSpec(shape)
        inputs["deepstack_1"] = tir.TensorSpec(shape)
        inputs["deepstack_2"] = tir.TensorSpec(shape)
        layouts["deepstack_0"] = "4W32C"
        layouts["deepstack_1"] = "4W32C"
        layouts["deepstack_2"] = "4W32C"
    if final:
        inputs["conditioning_mask"] = tir.TensorSpec((1, 1, 1, capacity))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts=layouts)
    if start == 0:
        inputs_embeds, rope_cos, rope_sin, active_tokens, key_cache, value_cache, ds0, ds1, ds2, *rest = graph.inputs
        deepstack_inputs: tuple[tir.TensorHandle, ...] = (ds0, ds1, ds2)
    else:
        inputs_embeds, rope_cos, rope_sin, active_tokens, key_cache, value_cache, *rest = graph.inputs
        deepstack_inputs = ()
    conditioning_mask = rest[0] if final else None

    hidden = compose_text_encoder(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        active_tokens=active_tokens,
        key_cache=key_cache,
        value_cache=value_cache,
        deepstack_inputs=deepstack_inputs,
        conditioning_mask=conditioning_mask,
        capacity=capacity,
        window=window,
        start=start,
        end=end,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        refiner_bits=refiner_bits,
    )
    out_spec = tir.TensorSpec((1, capacity, config.dit_hidden_size if final else width))
    outputs = {"text_features": (hidden, out_spec)} if final else {"hidden_states_out": (hidden, out_spec)}
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_{component}_chunked_t{capacity}_w{window}",
        component=component,
        inputs=inputs,
        outputs=outputs,
    )


def build_image_projection(
    config: DiTConfig,
    *,
    image_token_capacity: int,
    bits: int = 4,
    name: str | None = None,
) -> ComponentGraph:
    if image_token_capacity < 1:
        raise ValueError("image_token_capacity must be positive")
    inputs: dict[str, tir.TensorSpec] = {
        "image_tokens": tir.TensorSpec((1, image_token_capacity, config.patch_dim), "float16"),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (image_tokens,) = graph.inputs
    image_embeds = compose_image_projection(builder, graph, config, image_tokens=image_tokens, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_image_projection_i{image_token_capacity}",
        component="image_projection",
        inputs=inputs,
        outputs={
            "image_embeds": (
                image_embeds,
                tir.TensorSpec((1, image_token_capacity, config.hidden_size), "float16"),
            )
        },
    )


def build_denoiser(
    config: DiTConfig,
    *,
    packed_length: int,
    bits: int = 4,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    sensitive_bits: int = 8,
    name: str | None = None,
    layer_range: tuple[int, int] | None = None,
    component: str = "denoiser",
) -> ComponentGraph:
    if packed_length <= 0 or packed_length % 1024:
        raise ValueError("dynamic capacity must be a positive multiple of 1024")
    if sensitive_bits not in (4, 8):
        raise ValueError("sensitive_bits must be 4 or 8")
    start, end = (0, config.num_layers) if layer_range is None else layer_range
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= config.num_layers:
        raise ValueError("layer_range must be a nonempty interval within the DiT trunk")

    first, final = start == 0, end == config.num_layers
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, dim = config.hidden_size, config.attention_head_dim
    hidden_shape = (1, packed_length, width)

    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec(hidden_shape),
        **(
            {"timestep_features": tir.TensorSpec((2, config.freq_dim))}
            if first
            else {"timestep_embedding": tir.TensorSpec((2, config.time_embed_dim))}
        ),
        "adaln_selector": tir.TensorSpec((packed_length, 6)),
        "rope_cos": tir.TensorSpec((1, 1, packed_length, dim)),
        "rope_sin": tir.TensorSpec((1, 1, packed_length, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, packed_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    hidden_states, timestep_state, adaln_selector, rope_cos, rope_sin, attention_mask, active_tokens = graph.inputs
    main_out, temb_out = compose_denoiser(
        builder,
        graph,
        config,
        hidden_states=hidden_states,
        timestep_state=timestep_state,
        adaln_selector=adaln_selector,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        packed_length=packed_length,
        start=start,
        end=end,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
        sensitive_bits=sensitive_bits,
    )
    if final:
        outputs = {
            "image_velocities": (
                main_out,
                tir.TensorSpec((1, packed_length, config.num_pdd_heads, config.patch_dim)),
            )
        }
    else:
        outputs = {"hidden_states_out": (main_out, tir.TensorSpec(hidden_shape))}
        if temb_out is not None:
            outputs["timestep_embedding"] = (temb_out, tir.TensorSpec((2, config.time_embed_dim)))
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_{component}_dynamic_tok{packed_length}",
        component=component,
        inputs=inputs,
        outputs=outputs,
    )


def build_vae_encode(
    config: VAEConfig,
    *,
    tile_size: int = 256,
    bits: int = 8,
    name: str | None = None,
) -> ComponentGraph:
    ratio = config.spatial_compression_ratio
    if tile_size <= 0 or tile_size % ratio:
        raise ValueError(f"VAE tile_size must be a positive multiple of {ratio}")
    latent_size = tile_size // ratio
    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((1, config.in_channels, tile_size, tile_size), "float16"),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (hidden_states,) = graph.inputs
    moments = compose_vae_encode(builder, graph, config, hidden_states=hidden_states, bits=bits)
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_vae_encode_tile{tile_size}",
        component="vae_encode",
        inputs=inputs,
        outputs={
            "moments": (
                moments,
                tir.TensorSpec((1, 2 * config.latent_channels, latent_size, latent_size), "float16"),
            )
        },
    )


def build_vae_decode(
    config: VAEConfig,
    *,
    tile_size: int = 256,
    bits: int = 8,
    name: str | None = None,
) -> ComponentGraph:
    ratio = config.spatial_compression_ratio
    if tile_size <= 0 or tile_size % ratio:
        raise ValueError(f"VAE tile_size must be a positive multiple of {ratio}")
    latent_size = tile_size // ratio
    seq_len = latent_size * latent_size + config.decoder_num_register_tokens + 1
    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((1, config.latent_channels, latent_size, latent_size), "float16"),
    }
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (hidden_states,) = graph.inputs
    sample = compose_vae_decode(
        builder,
        graph,
        config,
        hidden_states=hidden_states,
        latent_size=latent_size,
        sequence_length=seq_len,
        bits=bits,
    )
    return finish_graph(
        builder,
        graph,
        name=name or f"minimax_h3_image_vae_decode_tile{tile_size}",
        component="vae_decode",
        inputs=inputs,
        outputs={"sample": (sample, tir.TensorSpec((1, config.out_channels, tile_size, tile_size), "float16"))},
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_denoiser",
    "build_image_projection",
    "build_text_encoder",
    "build_vae_decode",
    "build_vae_encode",
    "build_vision_encoder",
    "finish_graph",
]
