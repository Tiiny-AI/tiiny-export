"""Export specifications for Qwen3 Reranker."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextEmbeddingExporterConfig


Qwen3RerankerConfig = TextEmbeddingExporterConfig


MODELS: dict[str, Qwen3RerankerConfig] = {
    "qwen3_reranker_0.6b": Qwen3RerankerConfig(
        model_dir="Qwen/Qwen3-Reranker-0.6B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=28,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_reranker_4b": Qwen3RerankerConfig(
        model_dir="Qwen/Qwen3-Reranker-4B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=36,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_reranker_8b": Qwen3RerankerConfig(
        model_dir="Qwen/Qwen3-Reranker-8B",
        context_length=8192,
        input_sequence_length=512,
        llm_layers=36,
        hidden_size=None,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
