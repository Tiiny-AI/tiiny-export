"""Export specifications for Qwen3-VL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen3VLConfig:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    image_sizes: tuple[str, ...]
    vision_layers: int
    llm_layers: int
    embeddings: dict[str, str]
    vision_patch_size: int
    vision_spatial_merge_size: int
    vision_num_position_embeddings: int

MODELS: dict[str, Qwen3VLConfig] = {
    "qwen3_vl_8b": Qwen3VLConfig(
        model_dir="Qwen/Qwen3-VL-8B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        image_sizes=("768:768",),
        vision_layers=27,
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
    ),
    "qwen3_vl_4b": Qwen3VLConfig(
        model_dir="Qwen/Qwen3-VL-4B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        image_sizes=("768:768",),
        vision_layers=24,
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
    ),
}
