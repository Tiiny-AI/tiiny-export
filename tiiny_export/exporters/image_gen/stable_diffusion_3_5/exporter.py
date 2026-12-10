"""Component-pipeline exporter for Stable Diffusion 3.5."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from typing import Any

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.config_builder import SD35ConfigBuilder
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.specs import MODELS


class SD35Exporter(BaseComponentPipelineExporter):
    backend = "craft"

    _COMPONENT_DIR_NAMES = {
        "clip_l": "clip-l",
        "clip_g": "clip-g",
        "t5": "t5",
        "transformer": "transformer",
        "vae": "vae",
    }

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
        from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.specs import quantization_options

        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.specs import (
            build_component_specs as build_craft_specs,
        )

        return build_craft_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.specs import (
            build_groups as build_craft_groups,
        )

        return build_craft_groups(self.config, int8=self.int8, quant_groups=self.quant_groups)

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        component_dir = self._COMPONENT_DIR_NAMES.get(spec.name, spec.name.replace("_", "-"))
        return os.path.join(self.work_dir, f"{self.model_name}-{component_dir}")

    def _copy_runtime_assets(self) -> None:
        for component in ("tokenizer", "tokenizer_2", "tokenizer_3"):
            copy_tokenizer_files(
                os.path.join(self.model_dir, component),
                os.path.join(self.hmm_target_dir, component),
            )
        source = os.path.join(self.model_dir, "scheduler")
        target = os.path.join(self.hmm_target_dir, "scheduler")
        if os.path.isdir(source):
            shutil.copytree(source, target, dirs_exist_ok=True)

    def _build_config(self, registry: ArtifactRegistry) -> dict[str, Any]:
        return SD35ConfigBuilder(
            self.model_type,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry, model_name=self.model_name)

    def _pipeline_title(self) -> str:
        return f"ImageGen: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_runtime_assets]


def create_exporter(model_type: str, **kwargs: Any) -> SD35Exporter:
    return SD35Exporter(model_type, **kwargs)
