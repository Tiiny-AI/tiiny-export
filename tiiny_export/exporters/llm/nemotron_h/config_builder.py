"""Build a native Nemotron-H runtime config from materialized registry artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class NemotronHConfigBuilder:
    """Build native Nemotron-H config.json from materialized registry artifacts."""

    def __init__(self, *, model_dir: str | Path, output_dir: str | Path, config: Any, registry: Any) -> None:
        self.model_dir = model_dir
        self.output_dir = output_dir
        self.config = config
        self.registry = registry

    def build(self) -> dict[str, Any]:
        source = json.loads((Path(self.model_dir) / "config.json").read_text())
        if source.get("model_type") != "nemotron_h" or source.get("num_hidden_layers") != self.config.llm_layers:
            raise ValueError("Nemotron-H checkpoint does not match the deployment layer count")
        if self.config.input_sequence_lengths != (256, 1):
            raise ValueError("Nemotron-H runtime package requires 256-token prefill and single-token decode")
        if (
            not 256 <= self.config.context_length <= source["max_position_embeddings"]
            or self.config.context_length % 64
        ):
            raise ValueError("Nemotron-H runtime context must be aligned and fit the checkpoint")
        root = Path(self.output_dir).resolve()

        def local(value: str | None) -> str:
            if not value:
                raise RuntimeError("Missing Nemotron-H native runtime artifact")
            path = (root / value).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"missing or nonlocal Nemotron-H artifact: {value}")
            return path.relative_to(root).as_posix()

        component = self.registry.get_craft_component("llm")
        package = self.registry.get_weight_packages().get("llm")
        if component is None or package is None:
            raise RuntimeError("Missing materialized Nemotron-H Craft component")
        result: dict[str, Any] = dict(
            model_type="nemotron3_nano_4b",
            backend="craft",
            context_length=self.config.context_length,
            prefill_length=256,
            tokenizer_dir="tokenizer",
            embedding_path=local("token_embedding.safetensors"),
            weight_manifests={"llm": local(package["index"])},
        )
        local(package["data"])
        for mode, length in (("prefill", 256), ("decode", 1)):
            result[f"{mode}_path"] = local(self.registry.get_hmm("llm", length))
            result[f"{mode}_ports_path"] = local(self.registry.get_craft_port("llm", length))
        return result


def build_config(*, model_dir, output_dir, config, registry):
    return NemotronHConfigBuilder(
        model_dir=model_dir,
        output_dir=output_dir,
        config=config,
        registry=registry,
    ).build()
