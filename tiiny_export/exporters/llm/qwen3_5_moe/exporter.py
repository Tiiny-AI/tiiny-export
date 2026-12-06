"""Component-pipeline exporter for Qwen3.5/3.6 MoE."""

from __future__ import annotations

from typing import Callable

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.qwen3_5_moe.config_builder import Qwen3_5MoeConfigBuilder
from tiiny_export.exporters.llm.qwen3_5_moe.specs import MODELS


class Qwen3_5MoeExporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"
    model_configs = MODELS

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
            config=self.model_configs[model_type],
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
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

    def _copy_tokenizer(self) -> None:
        from .assets import validate_tokenizer_files

        validate_tokenizer_files(self.model_dir)
        super()._copy_tokenizer()

    def _write_generation_config(self) -> None:
        from tiiny_export.exporters.llm.qwen3_5_moe.assets import write_generation_config

        write_generation_config(
            output_dir=self.hmm_target_dir,
            model_name=self.model_name,
            transformers_version=self.config.generation_transformers_version,
        )

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return Qwen3_5MoeConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry, text_config=super()._build_config(registry))

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer, self._write_generation_config]


def create_exporter(model_type: str, **kwargs) -> Qwen3_5MoeExporter:
    return Qwen3_5MoeExporter(model_type, **kwargs)
