"""Export specifications for GPT-OSS."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class GptOssConfig(TextLLMExporterConfig):
    sliding_window: int

MODELS: dict[str, GptOssConfig] = {
    "gpt_oss_20b": GptOssConfig(
        model_dir="unsloth/gpt-oss-20b-BF16",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        sliding_window=128,
    ),
}
