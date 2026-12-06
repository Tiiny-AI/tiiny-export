"""Export specifications for Qwen3 MoE-VL."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen3MoEVLConfig:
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

MODELS: dict[str, Qwen3MoEVLConfig] = {
    "qwen3_vl_30b_a3b": Qwen3MoEVLConfig(
        model_dir="Qwen/Qwen3-VL-30B-A3B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        image_sizes=("512:512", "768:768", "1024:1024"),
        vision_layers=27,
        llm_layers=48,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
    ),
}
