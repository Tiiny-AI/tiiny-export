"""Export specifications for FireRed OCR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FireRedOCRConfig:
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


MODELS: dict[str, FireRedOCRConfig] = {
    "firered_ocr": FireRedOCRConfig(
        model_dir="FireRedTeam/FireRed-OCR",
        context_length=16384,
        input_sequence_lengths=(256, 1),
        image_sizes=("768:768",),
        vision_layers=24,
        llm_layers=28,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
    ),
}
