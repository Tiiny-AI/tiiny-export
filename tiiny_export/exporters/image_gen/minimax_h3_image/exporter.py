"""MiniMax H3 Image export and packaging through the shared component pipeline."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, AssetSpec, ComponentSpec, CraftBuildGroup

from .config_builder import MiniMaxH3ImageConfigBuilder
from .craft import specs as craft_specs
from .specs import MODEL_TYPE, MODELS, quantization_options


class MiniMaxH3ImageExporter(BaseComponentPipelineExporter):
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
    ) -> None:
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        self.model_type = model_type
        cfg = MODELS[model_type]
        if model_dir is not None:
            cfg = replace(cfg, model_dir=model_dir)
        self.config = replace(cfg, model_dir=str(Path(cfg.model_dir).resolve()))
        work = str((Path(project_root) / work_dir).resolve())
        super().__init__(
            model_dir=self.config.model_dir, project_root=project_root, work_dir=work, output_dir=output_dir
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        base_assets = (
            AssetSpec(str(Path(self.config.text_encoder_dir) / "config.json"), "model_config.json", True),
            AssetSpec(str(Path(self.config.vae_dir) / "config.json"), "vae_config.json", True),
            AssetSpec(str(Path(self.config.model_dir) / "pdd_config.json"), "pdd_config.json", True),
            AssetSpec(str(Path(self.config.model_dir) / "LICENSE"), "LICENSE", True),
        )
        specs = craft_specs.build_component_specs(self.config)
        return [replace(spec, assets=base_assets) if spec.kind == "runtime" else spec for spec in specs]

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        return craft_specs.build_groups(self.config, int8=self.int8, quant_groups=self.quant_groups)

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return os.path.join(self.work_dir, f"{self.model_name}-{spec.name}")

    def _copy_runtime_assets(self) -> None:
        destination = Path(self.hmm_target_dir)
        config = json.loads((Path(self.config.text_encoder_dir) / "config.json").read_text())
        (destination / "text_config.json").write_text(json.dumps(config["text_config"], indent=2) + "\n")
        tokenizer = Path(self.config.model_dir) / "tokenizer"
        if not (tokenizer / "tokenizer_config.json").is_file():
            raise FileNotFoundError(tokenizer / "tokenizer_config.json")
        copy_tokenizer_files(str(tokenizer), str(destination / "tokenizer"))
        shutil.copytree(self.config.processor_dir, destination / "processor", dirs_exist_ok=True)

    def _build_config(self, registry: ArtifactRegistry) -> dict[str, Any]:
        return MiniMaxH3ImageConfigBuilder(self.config, output_dir=self.hmm_target_dir).build(
            artifact_registry=registry,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_runtime_assets]

    def _pipeline_title(self) -> str:
        return f"ImageGen: {self.model_type} (t2i + edit, mixed INT4)"


def create_exporter(model_type: str = MODEL_TYPE, **kwargs: Any) -> MiniMaxH3ImageExporter:
    return MiniMaxH3ImageExporter(model_type, **kwargs)
