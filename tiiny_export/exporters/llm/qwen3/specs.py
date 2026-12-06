"""Export specifications for Qwen3."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


Qwen3Config = TextLLMExporterConfig

MODELS: dict[str, Qwen3Config] = {
    "qwen3_0.6b": Qwen3Config(
        model_dir="Qwen/Qwen3-0.6B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=28,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_4b": Qwen3Config(
        model_dir="Qwen/Qwen3-4B-Instruct-2507",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_8b": Qwen3Config(
        model_dir="Qwen/Qwen3-8B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
