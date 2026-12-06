"""MiniCPM-OCR component orchestration and runtime packaging."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import (
    ArtifactRegistry,
    ComponentSpec,
)
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter

from .config_builder import MiniCPMOcrConfigBuilder
from .specs import MODELS


class MiniCPMOcrExporter(BaseTextLLMExporter):
    pipeline_kind = "OCR"
    config_runtime_dependencies = ("token_embedding.safetensors",)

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
        super().__init__(
            model_type,
            config=MODELS[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        runtime_specs = [
            ComponentSpec(name="image_processor", kind="runtime"),
            ComponentSpec(name="generation", kind="runtime"),
        ]
        return [*build_component_specs(self.config), *runtime_specs]

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return MiniCPMOcrConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry, text_config=super()._build_config(registry))


def create_exporter(model_type: str, **kwargs) -> MiniCPMOcrExporter:
    return MiniCPMOcrExporter(model_type, **kwargs)
