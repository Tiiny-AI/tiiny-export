"""Native Craft integration with the component export pipeline.

Keep this package root free of eager compiler/SDK imports so package-only
flows that import ``craft.build`` never load ``tiiny_ir`` or ``mlir_hmcc``.
"""

from __future__ import annotations

from typing import Any


_LAZY_EXPORTS = {
    "CachePorts": ("llm", "CachePorts"),
    "ClearBlockMeans": ("attention", "ClearBlockMeans"),
    "ComponentGraph": ("graph", "ComponentGraph"),
    "CopyHidden": ("schedule", "CopyHidden"),
    "CraftAsyncScheduler": ("scheduler", "CraftAsyncScheduler"),
    "CraftCacheLayout": ("pipeline", "CraftCacheLayout"),
    "CraftCompileSamples": ("weights", "CraftCompileSamples"),
    "CraftExportPipeline": ("pipeline", "CraftExportPipeline"),
    "CraftGraphSpec": ("pipeline", "CraftGraphSpec"),
    "CraftWeightResolver": ("weights", "CraftWeightResolver"),
    "FP16_MASK_FLOOR": ("graph", "FP16_MASK_FLOOR"),
    "GraphBuilder": ("graph", "GraphBuilder"),
    "GraphEntry": ("pipeline", "GraphEntry"),
    "GroupedAttentionStage": ("attention", "GroupedAttentionStage"),
    "KeepToAttentionMask": ("graph", "KeepToAttentionMask"),
    "LookupAsset": ("artifacts", "LookupAsset"),
    "MeanGroupedAttentionStage": ("attention", "MeanGroupedAttentionStage"),
    "QuantPrecision": ("llm", "QuantPrecision"),
    "SharedPorts": ("llm", "SharedPorts"),
    "StaticAttentionStage": ("attention", "StaticAttentionStage"),
    "TextCraftPipeline": ("pipeline", "TextCraftPipeline"),
    "add_sdk_package": ("artifacts", "add_sdk_package"),
    "append_ping_pong_layers": ("schedule", "append_ping_pong_layers"),
    "bind_static_attention": ("attention", "bind_static_attention"),
    "chunked_prefill_cursors": ("schedule", "chunked_prefill_cursors"),
    "compute_worker_jobs": ("scheduler", "compute_worker_jobs"),
    "copy_windowed_prefix": ("schedule", "copy_windowed_prefix"),
    "decompose_static_windows": ("windowing", "decompose_static_windows"),
    "default_cpp_v2_build_options": ("pipeline", "default_cpp_v2_build_options"),
    "default_llm_build_options": ("llm", "default_llm_build_options"),
    "format_graph_name": ("pipeline", "format_graph_name"),
    "graph_block_signatures": ("scheduler", "graph_block_signatures"),
    "index_safetensors_dir": ("weights", "index_safetensors_dir"),
    "index_safetensors_file": ("weights", "index_safetensors_file"),
    "interleaved_to_half_rotate_norm": ("graph", "interleaved_to_half_rotate_norm"),
    "interleaved_to_half_rotate_proj": ("graph", "interleaved_to_half_rotate_proj"),
    "kv_cache_ports": ("llm", "kv_cache_ports"),
    "materialize_lookup_assets": ("artifacts", "materialize_lookup_assets"),
    "pack_kv_if_hmfp8": ("attention", "pack_kv_if_hmfp8"),
    "pack_routing_mean": ("attention", "pack_routing_mean"),
    "qkv_workspace_specs": ("attention", "qkv_workspace_specs"),
    "run_craft_tasks": ("scheduler", "run_craft_tasks"),
    "run_pipeline_debug_cli": ("pipeline", "run_pipeline_debug_cli"),
    "select_next_craft_task": ("scheduler", "select_next_craft_task"),
    "shared_length_ports": ("llm", "shared_length_ports"),
    "slugify_token": ("pipeline", "slugify_token"),
    "static_attention": ("attention", "static_attention"),
    "tile_sequence_op": ("schedule", "tile_sequence_op"),
    "token_embedding_asset": ("llm", "token_embedding_asset"),
    "validate_head_tile": ("attention", "validate_head_tile"),
    "validate_kv_precision": ("attention", "validate_kv_precision"),
    "validate_safe_name": ("pipeline", "validate_safe_name"),
    "with_named_ports": ("pipeline", "with_named_ports"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(f"{__name__}.{module_name}")
    return getattr(module, attr_name)
