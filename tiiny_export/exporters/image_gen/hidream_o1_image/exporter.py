"""Component-pipeline exporter for HiDream-O1-Image Dev."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from typing import Any

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.image_gen.hidream_o1_image.config_builder import HiDreamO1ConfigBuilder
from tiiny_export.exporters.image_gen.hidream_o1_image.specs import MODELS


class HiDreamO1ImageExporter(BaseComponentPipelineExporter):
    backend = "craft"
    config_sidecar_paths = {"scheduler": "scheduler/scheduler_config.json"}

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
        **_kwargs: Any,
    ) -> None:
        self.config = MODELS[model_type]
        self.model_type = model_type
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        from tiiny_export.exporters.image_gen.hidream_o1_image.craft.specs import quantization_options

        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from tiiny_export.exporters.image_gen.hidream_o1_image.craft.specs import (
            build_component_specs as build_craft_specs,
        )

        return build_craft_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        from tiiny_export.exporters.image_gen.hidream_o1_image.craft.specs import build_groups

        return build_groups(self.config, int8=self.int8, quant_groups=self.quant_groups)

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return os.path.join(self.work_dir, f"{self.model_name}-{spec.name}")

    def _copy_tokenizer(self) -> None:
        target = os.path.join(self.hmm_target_dir, "tokenizer")
        copy_tokenizer_files(self.model_dir, target)
        vocab = os.path.join(self.model_dir, "vocab.gguf")
        if os.path.isfile(vocab):
            shutil.copy2(vocab, os.path.join(target, "vocab.gguf"))

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return HiDreamO1ConfigBuilder(
            self.model_type,
            output_dir=self.hmm_target_dir,
        ).build(
            artifact_registry=registry,
            model_name=self.model_name,
        )

    def _pipeline_title(self) -> str:
        return f"ImageGen: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs) -> HiDreamO1ImageExporter:
    return HiDreamO1ImageExporter(model_type, **kwargs)
