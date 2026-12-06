"""Export specifications for Nemotron 3 Embed."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Nemotron3EmbeddingConfig:
    model_dir: str
    input_sequence_lengths: tuple[int, ...]
    llm_layers: int
    hidden_size: int | None
    embeddings: dict[str, str]


MODELS: dict[str, Nemotron3EmbeddingConfig] = {
    "nemotron_3_embedding_1b": Nemotron3EmbeddingConfig(
        model_dir="nvidia/Nemotron-3-Embed-1B-BF16",
        input_sequence_lengths=(1024, 2048, 4096),
        llm_layers=16,
        hidden_size=2048,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "nemotron_3_embedding_8b": Nemotron3EmbeddingConfig(
        model_dir="nvidia/Nemotron-3-Embed-8B-BF16",
        input_sequence_lengths=(1024, 2048, 4096),
        llm_layers=34,
        hidden_size=4096,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
