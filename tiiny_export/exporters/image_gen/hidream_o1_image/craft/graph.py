"""Graph interface contracts and builders for HiDream-O1-Image Dev."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .denoiser import CachePorts, DenoiserConfig, compose_cached_denoiser, compose_prefill
from .vision import VisionConfig, compose_vision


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


def hidream_cached_capacities(
    *,
    prefix_length: int,
    pixel_capacity: int,
) -> tuple[int, int, int]:
    """Compute aligned ``(padded_prefix, image_capacity, cache_capacity)`` shared by prefill & denoiser."""
    if prefix_length <= 0 or pixel_capacity <= 0:
        raise ValueError("prefix_length and pixel_capacity must be positive")
    align = 512 if (prefix_length + 1 + pixel_capacity) >= 512 else 64
    padded_prefix = ceil_multiple(prefix_length, align)
    image_capacity = ceil_multiple(1 + pixel_capacity, align)
    cache_capacity = ceil_multiple(prefix_length + image_capacity, align)
    return padded_prefix, image_capacity, cache_capacity


def make_hmfp8_cache_ports(heads: int, capacity: int, head_dim: int) -> CachePorts[tir.CacheSpec]:
    """Declare aligned ``g32e8`` BHSD K (axis=3) and V (axis=2) cache ports."""
    shape = (1, heads, capacity, head_dim)
    return CachePorts(
        key=tir.CacheSpec(shape, "int8", role="k", packing=tir.Hmfp8Packing(3)),
        value=tir.CacheSpec(shape, "int8", role="v", packing=tir.Hmfp8Packing(2)),
    )


def _build_prefill_graph(
    config: DenoiserConfig,
    *,
    component: str,
    name: str,
    prefix_length: int,
    pixel_capacity: int,
    with_deepstack: bool,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> ComponentGraph:
    padded_prefix, _, cache_capacity = hidream_cached_capacities(
        prefix_length=prefix_length,
        pixel_capacity=pixel_capacity,
    )
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.head_dim

    inputs: dict[str, tir.TensorSpec] = {
        "text_embeds": tir.TensorSpec((1, prefix_length, width)),
        "position_cos": tir.TensorSpec((1, padded_prefix, dim)),
        "position_sin": tir.TensorSpec((1, padded_prefix, dim)),
        "attention_mask": tir.TensorSpec((1, 1, padded_prefix, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }
    if with_deepstack:
        inputs["deepstack_visual_embed_0"] = tir.TensorSpec((1, prefix_length, width))
        inputs["deepstack_visual_embed_1"] = tir.TensorSpec((1, prefix_length, width))
        inputs["deepstack_visual_embed_2"] = tir.TensorSpec((1, prefix_length, width))

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        text_embeds,
        position_cos,
        position_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        *deepstack_embeds,
    ) = graph.inputs
    ports = make_hmfp8_cache_ports(heads, cache_capacity, dim)
    text_hidden = compose_prefill(
        builder,
        graph,
        config,
        text_embeds=text_embeds,
        position_cos=position_cos,
        position_sin=position_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        deepstack_visual_embeds=tuple(deepstack_embeds),
        ports=ports,
        prefix_length=prefix_length,
        padded_prefix=padded_prefix,
        cache_capacity=cache_capacity,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=name,
        component=component,
        inputs=inputs,
        outputs={"text_hidden": (text_hidden, tir.TensorSpec((1, prefix_length, width)))},
    )


def build_text_prefill(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 1024,
    image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the one-shot T2I causal text prefill graph populating the shared HMFP8 KV cache."""
    _, _, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=image_token_capacity,
    )
    return _build_prefill_graph(
        config,
        component="text_prefill",
        name=f"text_prefill_t{text_sequence_length}_c{cache_capacity}",
        prefix_length=text_sequence_length,
        pixel_capacity=image_token_capacity,
        with_deepstack=False,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def build_reference_text_prefill(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 2560,
    target_image_token_capacity: int = 4224,
    reference_image_token_capacity: int = 10240,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the one-shot reference-edit prefix prefill graph (with DeepStack layers 0..2)."""
    if target_image_token_capacity <= 0 or reference_image_token_capacity <= 0:
        raise ValueError("reference prefill image capacities must be positive")
    pixel_capacity = target_image_token_capacity + reference_image_token_capacity
    _, _, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
    )
    return _build_prefill_graph(
        config,
        component="reference_text_prefill",
        name=f"reference_text_prefill_t{text_sequence_length}_c{cache_capacity}",
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
        with_deepstack=True,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def _build_cached_denoiser_graph(
    config: DenoiserConfig,
    *,
    component: str,
    name: str,
    text_sequence_length: int,
    target_image_token_capacity: int,
    reference_image_token_capacity: int,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> ComponentGraph:
    pixel_capacity = target_image_token_capacity + reference_image_token_capacity
    _, image_capacity, cache_capacity = hidream_cached_capacities(
        prefix_length=text_sequence_length,
        pixel_capacity=pixel_capacity,
    )
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    heads, dim = config.num_attention_heads, config.head_dim

    inputs: dict[str, tir.TensorSpec] = {
        "pixel_patches": tir.TensorSpec((1, pixel_capacity, config.patch_dim)),
        "timestep_frequency": tir.TensorSpec((1, config.timestep_frequency_dim)),
        "position_cos": tir.TensorSpec((1, image_capacity, dim)),
        "position_sin": tir.TensorSpec((1, image_capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "active_image_tokens": tir.TensorSpec((1,), "int32"),
        "kv_store_length": tir.TensorSpec((1,), "int32"),
        "total_active_tokens": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    (
        pixel_patches,
        timestep_frequency,
        position_cos,
        position_sin,
        attention_mask,
        past_seq_length,
        active_image_tokens,
        kv_store_length,
        total_active_tokens,
    ) = graph.inputs
    ports = make_hmfp8_cache_ports(heads, cache_capacity, dim)
    x_pred = compose_cached_denoiser(
        builder,
        graph,
        config,
        pixel_patches=pixel_patches,
        timestep_frequency=timestep_frequency,
        position_cos=position_cos,
        position_sin=position_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        active_image_tokens=active_image_tokens,
        kv_store_length=kv_store_length,
        total_active_tokens=total_active_tokens,
        ports=ports,
        pixel_capacity=pixel_capacity,
        image_capacity=image_capacity,
        cache_capacity=cache_capacity,
        target_image_token_capacity=target_image_token_capacity,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=name,
        component=component,
        inputs=inputs,
        outputs={"x_pred": (x_pred, tir.TensorSpec((1, target_image_token_capacity, config.patch_dim)))},
    )


def build_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 1024,
    image_token_capacity: int = 4224,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the per-step 1D-mask cached T2I denoiser graph (consumes ``text_prefill`` KV cache)."""
    if text_sequence_length <= 0 or image_token_capacity <= 0:
        raise ValueError("text_sequence_length and image_token_capacity must be positive")
    return _build_cached_denoiser_graph(
        config,
        component="denoiser",
        name=f"denoiser_t{text_sequence_length}_i{image_token_capacity}",
        text_sequence_length=text_sequence_length,
        target_image_token_capacity=image_token_capacity,
        reference_image_token_capacity=0,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def build_reference_denoiser(
    config: DenoiserConfig,
    *,
    text_sequence_length: int = 2560,
    target_image_token_capacity: int = 4224,
    reference_image_token_capacity: int = 10240,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    """Build the per-step 1D-mask cached reference denoiser (consumes ``reference_text_prefill`` KV cache)."""
    if text_sequence_length <= 0 or target_image_token_capacity <= 0 or reference_image_token_capacity <= 0:
        raise ValueError("reference denoiser capacities must be positive")
    graph_name = (
        f"reference_denoiser_t{text_sequence_length}_i{target_image_token_capacity}_r{reference_image_token_capacity}"
    )
    return _build_cached_denoiser_graph(
        config,
        component="reference_denoiser",
        name=graph_name,
        text_sequence_length=text_sequence_length,
        target_image_token_capacity=target_image_token_capacity,
        reference_image_token_capacity=reference_image_token_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def build_vision(
    config: VisionConfig,
    *,
    max_patch_tokens: int = 576,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if max_patch_tokens <= 0 or max_patch_tokens % 4:
        raise ValueError("HiDream vision max_patch_tokens must be a positive multiple of 4")
    length = max_patch_tokens

    inputs: dict[str, tir.TensorSpec] = {
        "hidden_states": tir.TensorSpec((length, config.hidden_size)),
        "pos_indices": tir.TensorSpec((4, length), "int32"),
        "pos_weights": tir.TensorSpec((4, length)),
        "rotary_pos_ids": tir.TensorSpec((length, 2), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, length, length)),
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
        max_grid_hw=max_patch_tokens,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"vision_p{length}",
        component="vision",
        inputs=inputs,
        outputs={
            "pooler_output": (pooler_output, output_spec),
            "deepstack_features_0": (ds0, output_spec),
            "deepstack_features_1": (ds1, output_spec),
            "deepstack_features_2": (ds2, output_spec),
        },
    )


__all__ = [
    "ComponentGraph",
    "GraphBuilder",
    "build_denoiser",
    "build_reference_denoiser",
    "build_reference_text_prefill",
    "build_text_prefill",
    "build_vision",
    "finish_graph",
    "hidream_cached_capacities",
    "make_hmfp8_cache_ports",
]
