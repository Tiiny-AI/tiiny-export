"""Export specifications for MiniCPM-V 4.6."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MiniCPMV4_6Config:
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
    downsample_mode: str
    image_token_num: int

MODELS: dict[str, MiniCPMV4_6Config] = {
    "minicpmv4_6": MiniCPMV4_6Config(
        model_dir="openbmb/MiniCPM-V-4.6",
        # The text tower supports 262144 positions, but the exported KV cache is
        # capped to the same 65536 the sibling MiniCPM-V exporters use.
        context_length=65536,
        input_sequence_lengths=(256, 1),
        # One static tile profile. HF can produce other aspect-preserving tile grids;
        # runtime rejects tiles without a matching exported profile.
        image_sizes=("448:448",),
        vision_layers=27,
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=14,
        vision_image_size=980,
        vision_hidden_size=1152,
        llm_hidden_size=1024,
        # Only the 4x mode is exported: it skips the in-ViT window-attention merger,
        # so a 32x32 tile yields 256 tokens after the single 2x2 post-encoder merge.
        downsample_mode="4x",
        image_token_num=256,
    ),
}
