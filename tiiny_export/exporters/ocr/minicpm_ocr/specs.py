"""MiniCPM-OCR recognition profiles and checkpoint contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class MiniCPMOcrConfig(TextLLMExporterConfig):
    vision_patch_capacities: tuple[int, ...] = (1024, 2048)


MODELS = {
    "minicpm_ocr": MiniCPMOcrConfig(
        model_dir="openbmb/MiniCPM-OCR-1.0",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    )
}


def read_metadata(model_dir: str) -> dict:
    directory = Path(model_dir)
    config = json.loads((directory / "config.json").read_text())
    processor = json.loads((directory / "preprocessor_config.json").read_text())
    if config.get("model_type") != "minicpm_ocr":
        raise ValueError("Expected a minicpm_ocr checkpoint")
    if config.get("downsample_mode", "4x") != "4x" or processor.get("downsample_mode", "4x") != "4x":
        raise ValueError("MiniCPM-OCR export supports only 4x downsampling")
    if config.get("merge_kernel_size", [2, 2]) != [2, 2] or config.get("merger_times", 1) != 1:
        raise ValueError("MiniCPM-OCR export requires one 2x2 merger")
    vision, text = config["vision_config"], config["text_config"]
    if text["model_type"] != "qwen3_5_text":
        raise ValueError("Expected the Qwen3.5 text tower")
    if (
        text["num_hidden_layers"] != 24
        or text["layer_types"] != ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6
    ):
        raise ValueError("MiniCPM-OCR export requires the 24-layer 3-linear/1-full topology")
    if vision.get("num_channels", 3) != 3:
        raise ValueError("MiniCPM-OCR vision export requires RGB input")
    if processor["patch_size"] != vision["patch_size"]:
        raise ValueError("Processor and vision patch sizes disagree")
    return {"config": config, "vision": vision, "text": text, "processor": processor}
