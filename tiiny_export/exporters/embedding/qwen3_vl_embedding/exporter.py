"""Component-pipeline exporter for Qwen3-VL Embedding."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.vision_language_exporter import BaseVisionLanguageExporter
from tiiny_export.exporters.embedding.qwen3_vl_embedding.config_builder import (
    Qwen3VLEmbeddingConfigBuilder,
)
from tiiny_export.exporters.embedding.qwen3_vl_embedding.specs import MODELS


class Qwen3VLEmbeddingExporter(BaseVisionLanguageExporter):
    llm_stage_name = "llm"
    pipeline_kind = "VLM Embedding"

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
        config = MODELS[model_type]
        super().__init__(
            model_type=model_type,
            config=config,
            model_dir=model_dir or config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self):
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config,
            export_fn=self._export_craft_component,
            vision_export_fn=self._export_craft_vision_component,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _export_craft_vision_component(self, **params):
        from .craft.export import export_vision_craft_bundle

        return export_vision_craft_bundle(**params)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return Qwen3VLEmbeddingConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            create_time=self._get_current_time(),
        ).build(artifact_registry=registry)


def create_exporter(model_type: str, **kwargs) -> Qwen3VLEmbeddingExporter:
    return Qwen3VLEmbeddingExporter(model_type, **kwargs)
