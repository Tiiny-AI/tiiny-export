"""Qwen-Image 2.1 exporter."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Callable

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, AssetSpec, ComponentSpec
from tiiny_export.exporters.image_gen.qwenimage21.config_builder import QwenImage21ConfigBuilder
from tiiny_export.exporters.image_gen.qwenimage21.specs import MODELS, component_dir_name


class QwenImage21Exporter(BaseComponentPipelineExporter):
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
        quant_groups: dict | None = None,
    ) -> None:
        self.model_type = model_type
        self.config = MODELS[model_type]
        self.int8 = int8
        self.quant_groups = quant_groups
        from .craft.specs import quantization_options

        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        specs = build_component_specs(self.config)
        assets = (
            AssetSpec(
                os.path.abspath(os.path.join(self.model_dir, "processor", "tokenizer_config.json")),
                "processor/tokenizer_config.json",
                required=True,
            ),
            AssetSpec(
                os.path.abspath(os.path.join(self.model_dir, "scheduler", "scheduler_config.json")),
                "scheduler/scheduler_config.json",
                required=True,
            ),
        )
        return [replace(spec, assets=assets) if spec.kind == "runtime" else spec for spec in specs]

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return os.path.join(self.work_dir, f"{self.model_name}-{component_dir_name(spec.name)}")

    def _copy_tokenizer(self) -> None:
        for relative in ("processor/tokenizer_config.json", "scheduler/scheduler_config.json"):
            if not (Path(self.model_dir) / relative).is_file():
                raise FileNotFoundError(f"missing runtime asset: {relative}")
        # `processor/` holds the Qwen3-VL processor and tokenizer; the scheduler lives under its own
        # directory. Both are copied verbatim so the runtime reads the same prompt template the checkpoint
        # was trained with.
        for component in ("processor", "scheduler"):
            copy_tokenizer_files(os.path.join(self.model_dir, component), os.path.join(self.hmm_target_dir, component))

    def _copy_component_metadata(self) -> None:
        for component in ("text_encoder", "transformer", "vae"):
            for filename in ("config.json", "generation_config.json"):
                source = Path(self.model_dir) / component / filename
                if source.is_file():
                    self._copy_component_asset(
                        AssetSpec(
                            source_name=str(source),
                            target_name=f"{component}/{filename}",
                            required=True,
                        )
                    )

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return QwenImage21ConfigBuilder(self.model_type, output_dir=self.hmm_target_dir).build(
            artifact_registry=registry, model_name=self.model_name
        )

    def _pipeline_title(self) -> str:
        return f"ImageGen: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer, self._copy_component_metadata]


def create_exporter(model_type: str, **kwargs) -> QwenImage21Exporter:
    return QwenImage21Exporter(model_type, **kwargs)
