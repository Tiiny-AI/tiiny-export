"""Graph interface contracts for SenseNova U1 / U1.5."""

from __future__ import annotations

from math import gcd

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder

from .dynamic_model import compose_dynamic_image_llm
from .model import SenseNovaModelConfig, compose_image_condition_prefill, compose_text_llm


CACHE_PORT_FORMAT = "model_layers_{global_layer}_self_attn_{field_initial}cache_input"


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


def build_text_llm(
    config: SenseNovaModelConfig,
    *,
    component: str,
    sequence_length: int,
    cache_capacity: int = 12288,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or cache_capacity < sequence_length:
        raise ValueError("text sequence_length must be positive and within cache_capacity")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "cos_emb": tir.TensorSpec((1, 1, sequence_length, config.head_dim // 2)),
        "sin_emb": tir.TensorSpec((1, 1, sequence_length, config.head_dim // 2)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, cos_emb, sin_emb, past_seq_length, current_input_length = graph.inputs
    logits = compose_text_llm(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        cos_emb=cos_emb,
        sin_emb=sin_emb,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        sequence_length=sequence_length,
        cache_capacity=cache_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"{component}_{cache_capacity}_{sequence_length}",
        component=component,
        inputs=inputs,
        outputs={"logits": (logits, tir.TensorSpec((1, 1, config.vocab_size)))},
    )


def build_image_condition_prefill(
    config: SenseNovaModelConfig,
    *,
    sequence_length: int = 1024,
    cache_capacity: int = 12288,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or cache_capacity < sequence_length:
        raise ValueError("condition sequence_length must be positive and within cache_capacity")

    inputs: dict[str, tir.TensorSpec] = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "rope_cos": tir.TensorSpec((1, 1, 2 * sequence_length, config.head_dim // 2)),
        "rope_sin": tir.TensorSpec((1, 1, 2 * sequence_length, config.head_dim // 2)),
        "attention_mask": tir.TensorSpec((1, 1, sequence_length, cache_capacity)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, rope_cos, rope_sin, attention_mask, past_seq_length, current_input_length = graph.inputs
    logits = compose_image_condition_prefill(
        builder,
        graph,
        config,
        inputs_embeds=inputs_embeds,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        sequence_length=sequence_length,
        cache_capacity=cache_capacity,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"image_condition_prefill_{cache_capacity}_{sequence_length}",
        component="image_condition_prefill",
        inputs=inputs,
        outputs={"logits": (logits, tir.TensorSpec((1, 1, config.vocab_size)))},
    )


def build_dynamic_image_llm(
    config: SenseNovaModelConfig,
    *,
    component: str,
    image_token_capacity: int = 4608,
    cache_capacity: int = 12288,
    export_core: bool = True,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    window: int | None = None,
) -> ComponentGraph:
    """Build single-bucket dynamic SenseNova image_llm_core / denoiser with windowed QKV/FFN."""
    if image_token_capacity <= 0 or image_token_capacity % 64 or cache_capacity <= 0:
        raise ValueError("dynamic SenseNova requires 64-aligned image_token_capacity and positive cache_capacity")
    if window is None:
        window = gcd(image_token_capacity, 512)
    elif window <= 0 or window % 64 or image_token_capacity % window:
        raise ValueError("window must be positive, 64-aligned, and divide image_token_capacity")

    total_width = cache_capacity + image_token_capacity
    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    branch_dim = config.head_dim // 2

    out_name = "hidden_states" if export_core else "x_pred"
    out_dim = config.hidden_size if export_core else config.output_patch_dim
    output_spec = tir.TensorSpec((1, image_token_capacity, out_dim))

    inputs: dict[str, tir.TensorSpec] = {
        "image_embeds": tir.TensorSpec((1, image_token_capacity, config.hidden_size)),
        "timestep_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "noise_scale_embeds": tir.TensorSpec((1, 1, config.frequency_embedding_size)),
        "rope_cos": tir.TensorSpec((1, 1, 2 * image_token_capacity, branch_dim)),
        "rope_sin": tir.TensorSpec((1, 1, 2 * image_token_capacity, branch_dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, total_width)),
        "past_seq_length": tir.TensorSpec((1,), "int32"),
        "current_input_length": tir.TensorSpec((1,), "int32"),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }

    builder = GraphBuilder(bits, layer_input_format=CACHE_PORT_FORMAT)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    (
        image_embeds,
        timestep_embeds,
        noise_scale_embeds,
        rope_cos,
        rope_sin,
        attention_mask,
        past_seq_length,
        current_input_length,
        active_tokens,
    ) = graph.inputs
    out_buf = compose_dynamic_image_llm(
        builder,
        graph,
        config,
        image_embeds=image_embeds,
        timestep_embeds=timestep_embeds,
        noise_scale_embeds=noise_scale_embeds,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        past_seq_length=past_seq_length,
        current_input_length=current_input_length,
        active_tokens=active_tokens,
        output_spec=output_spec,
        image_token_capacity=image_token_capacity,
        cache_capacity=cache_capacity,
        window=window,
        export_core=export_core,
        bits=bits,
        attention_bits=attn_bits,
        ffn_bits=mlp_bits,
    )
    return finish_graph(
        builder,
        graph,
        name=f"{component}_{image_token_capacity}_cacheconcat",
        component=component,
        inputs=inputs,
        outputs={out_name: (out_buf, output_spec)},
    )


__all__ = [
    "CACHE_PORT_FORMAT",
    "ComponentGraph",
    "GraphBuilder",
    "build_dynamic_image_llm",
    "build_image_condition_prefill",
    "build_text_llm",
    "finish_graph",
]
