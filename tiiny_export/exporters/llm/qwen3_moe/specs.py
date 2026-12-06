"""Export specifications for Qwen3 MoE."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


Qwen3MoeConfig = TextLLMExporterConfig

MODELS: dict[str, Qwen3MoeConfig] = {
    "qwen3_30b_a3b": Qwen3MoeConfig(
        model_dir="Qwen/Qwen3-30B-A3B-Instruct-2507",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=48,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
