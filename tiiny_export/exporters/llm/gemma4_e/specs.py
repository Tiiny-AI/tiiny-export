"""Export specifications for Gemma 4 E-series."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class Gemma4Config(TextLLMExporterConfig):
    sliding_window: int
    # Trailing layers that carry no cache of their own and reuse the KV published by the
    # last non-shared layer of the same attention type. Only these layers get a cache input,
    # so the graph has `llm_layers - num_kv_shared_layers` cache pairs, not `llm_layers`.
    num_kv_shared_layers: int = 0

MODELS: dict[str, Gemma4Config] = {
    "gemma4_e2b": Gemma4Config(
        model_dir="google/gemma-4-E2B-it",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=35,
        embeddings={
            "token_embedding.safetensors": "token_embedding.safetensors",
            "per_layer_embedding.safetensors": "per_layer_embedding.safetensors",
        },
        sliding_window=512,
        num_kv_shared_layers=20,
    ),
    "gemma4_e4b": Gemma4Config(
        model_dir="google/gemma-4-E4B-it",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=42,
        embeddings={
            "token_embedding.safetensors": "token_embedding.safetensors",
            "per_layer_embedding.safetensors": "per_layer_embedding.safetensors",
        },
        sliding_window=512,
        num_kv_shared_layers=18,
    ),
}

def get_vision_metadata(model_dir: str, max_soft_tokens: int = 140) -> dict:
    config = json.loads((Path(model_dir) / "config.json").read_text())
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("Gemma 4 vision export requires a checkpoint with vision_config")
    if max_soft_tokens != 140:
        raise ValueError("The single-prefill vision profile uses 140 soft tokens")
    if vision.get("model_type") != "gemma4_vision":
        raise ValueError("Gemma4-E requires the transformer vision encoder")
    if vision["head_dim"] not in (64, 72):
        raise ValueError("Gemma4 vision supports head_dim 64 or 72")
    patch_count = max_soft_tokens * vision["pooling_kernel_size"] ** 2
    metadata = {
        "max_soft_tokens": max_soft_tokens,
        "patch_capacity": (patch_count + 63) // 64 * 64,
        "output_capacity": (max_soft_tokens + 63) // 64 * 64,
        "architecture": "encoder",
        "patch_size": vision["patch_size"],
        "num_hidden_layers": vision["num_hidden_layers"],
        "pooling_kernel_size": vision["pooling_kernel_size"],
        "image_token_id": config["image_token_id"],
        "pad_token_id": config["text_config"]["pad_token_id"],
        "embedding_len": config["text_config"]["hidden_size"],
        "bidirectional_attention": config["text_config"].get("use_bidirectional_attention") == "vision",
    }
    metadata.update(
        head_dim=vision["head_dim"],
        aligned_head_dim=(vision["head_dim"] + 63) // 64 * 64,
        standardize=vision["standardize"],
        rope_theta=vision["rope_parameters"]["rope_theta"],
    )
    return metadata
