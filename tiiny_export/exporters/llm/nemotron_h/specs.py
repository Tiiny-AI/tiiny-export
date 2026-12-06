"""Nemotron-H native component and production deployment preset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tiiny_export.exporters.common.component_spec import AssetSpec, ComponentSpec


@dataclass(frozen=True)
class NemotronHConfig:
    model_dir: str = "nvidia/NVIDIA-Nemotron-3-Nano-4B"
    context_length: int = 65536
    input_sequence_lengths: tuple[int, ...] = (256, 1)
    llm_layers: int = 42


MODELS = {"nemotron3_nano_4b": NemotronHConfig()}


def build_runtime_specs(*, model_dir: str) -> list[ComponentSpec]:
    source = Path(model_dir).absolute()
    assets: list[AssetSpec] = []
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
    ):
        assets.append(
            AssetSpec(
                str(source / name),
                f"tokenizer/{name}",
                required=name in {"config.json", "tokenizer.json", "tokenizer_config.json"},
            )
        )
    return [
        ComponentSpec(
            name="text_runtime", kind="runtime", export_fn=None, assets=tuple(assets)
        )
    ]
