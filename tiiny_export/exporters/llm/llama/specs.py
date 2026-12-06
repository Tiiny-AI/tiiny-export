"""Export specifications for Llama family."""

from __future__ import annotations

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


LlamaConfig = TextLLMExporterConfig

MODELS: dict[str, LlamaConfig] = {
    "llama_3_1_8b": LlamaConfig(
        model_dir="meta-llama/Llama-3.1-8B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=32,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "llama_3_2_3b": LlamaConfig(
        model_dir="meta-llama/Llama-3.2-3B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=28,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "llama_3_2_1b": LlamaConfig(
        model_dir="meta-llama/Llama-3.2-1B-Instruct",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=16,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "minicpm5_1b": LlamaConfig(
        model_dir="OpenBMB/MiniCPM5-1B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
