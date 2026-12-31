"""Component-pipeline exporter for Fish Audio Drama 3."""

from __future__ import annotations

from dataclasses import replace

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup

from .config_builder import FishDrama3ConfigBuilder
from .craft.specs import build_component_specs, build_groups
from .specs import MODELS, parse_context


class FishDrama3Exporter(BaseComponentPipelineExporter):
    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        context_length: int | str | None = None,
        codec_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
    ) -> None:
        self.model_type = model_type
        self.config = MODELS[model_type]
        if context_length is not None:
            self.config = replace(self.config, context_length=parse_context(context_length))
        self.codec_dir = codec_dir
        self.int8 = int8
        self.quant_groups = quant_groups
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        return build_component_specs(self.config, model_dir=self.model_dir)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        return build_groups(
            self.config,
            model_dir=self.model_dir,
            codec_dir=self.codec_dir,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return FishDrama3ConfigBuilder(cfg=self.config, model_dir=self.model_dir, output_dir=self.hmm_target_dir).build(
            artifact_registry=registry
        )

    def _pipeline_title(self) -> str:
        return "Fish Audio Drama 3"


def create_exporter(model_type: str, **kwargs) -> FishDrama3Exporter:
    return FishDrama3Exporter(model_type, **kwargs)
