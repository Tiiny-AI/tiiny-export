"""Export specifications for Ministral 3."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


Ministral3Config = TextLLMExporterConfig

MODELS: dict[str, Ministral3Config] = {
    "ministral_3_3b": Ministral3Config(
        model_dir="mistralai/Ministral-3-3B-Instruct-2512-BF16",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=26,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "ministral_3_8b": Ministral3Config(
        model_dir="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=34,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
