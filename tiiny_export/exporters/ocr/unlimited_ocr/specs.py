"""Export specifications for Unlimited-OCR."""

from __future__ import annotations

from dataclasses import dataclass


VISION_TOKEN_ASSET = "vision_tokens.safetensors"
ROPE_PARAMETERS_ASSET = "rope_parameters.safetensors"


@dataclass(frozen=True)
class UnlimitedOCRConfig:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    llm_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    sliding_window: int
    global_image_size: int
    local_image_size: int
    embeddings: dict[str, str]


MODELS: dict[str, UnlimitedOCRConfig] = {
    "unlimited_ocr": UnlimitedOCRConfig(
        model_dir="PaddlePaddle/Unlimited-OCR",
        context_length=3072,
        input_sequence_lengths=(256, 1),
        llm_layers=12,
        hidden_size=1280,
        num_attention_heads=10,
        num_key_value_heads=10,
        head_dim=128,
        vocab_size=129280,
        sliding_window=128,
        global_image_size=1024,
        local_image_size=640,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
