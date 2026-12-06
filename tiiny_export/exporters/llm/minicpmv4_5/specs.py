"""Export specifications for MiniCPM-V 4.5."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MiniCPMV4_5Config:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    image_sizes: tuple[str, ...]
    vision_layers: int
    llm_layers: int
    embeddings: dict[str, str]
    vision_patch_size: int
    vision_image_size: int
    vision_hidden_size: int
    llm_hidden_size: int
    resampler_max_size: tuple[int, int]
    query_num: int
    image_token_num: int

MODELS: dict[str, MiniCPMV4_5Config] = {
    "minicpmv4_5": MiniCPMV4_5Config(
        model_dir="openbmb/MiniCPM-V-4_5",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        image_sizes=("448:448", "896:896", "1120:1120"),
        vision_layers=27,
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=14,
        vision_image_size=980,
        vision_hidden_size=1152,
        llm_hidden_size=4096,
        # The processor represents every source/slice image as a 448x448
        # vision tile: 448 / 14 = 32 patches per side.
        resampler_max_size=(32, 32),
        query_num=64,
        image_token_num=64,
    ),
}
