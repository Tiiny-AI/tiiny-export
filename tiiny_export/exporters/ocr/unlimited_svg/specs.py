"""Export specifications for Unlimited-SVG."""

from __future__ import annotations

from dataclasses import dataclass


TOKEN_EMBEDDING_ASSET = "token_embedding.safetensors"
VISION_TOKEN_ASSET = "vision_tokens.safetensors"


@dataclass(frozen=True)
class UnlimitedSVGConfig:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    image_sizes: tuple[int, ...]
    llm_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    embeddings: dict[str, str]


MODELS: dict[str, UnlimitedSVGConfig] = {
    "unlimited_svg": UnlimitedSVGConfig(
        model_dir="baidu/Unlimited-SVG",
        context_length=32768,
        input_sequence_lengths=(256, 1),
        image_sizes=(2048,),
        llm_layers=12,
        hidden_size=1280,
        num_attention_heads=10,
        num_key_value_heads=10,
        head_dim=128,
        vocab_size=129280,
        embeddings={TOKEN_EMBEDDING_ASSET: TOKEN_EMBEDDING_ASSET},
    ),
}
