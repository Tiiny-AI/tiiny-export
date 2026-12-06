"""Export specifications for Qwen3 Embedding."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextEmbeddingExporterConfig


Qwen3EmbeddingConfig = TextEmbeddingExporterConfig


MODELS: dict[str, Qwen3EmbeddingConfig] = {
    "qwen3_embedding_0.6b": Qwen3EmbeddingConfig(
        model_dir="Qwen/Qwen3-Embedding-0.6B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=28,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_embedding_4b": Qwen3EmbeddingConfig(
        model_dir="Qwen/Qwen3-Embedding-4B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=36,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_embedding_8b": Qwen3EmbeddingConfig(
        model_dir="Qwen/Qwen3-Embedding-8B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=36,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
