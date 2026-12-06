"""Nemotron-H native stage orchestration and manifest-based runtime packaging."""

from __future__ import annotations

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter

from .config_builder import NemotronHConfigBuilder
from .specs import MODELS


class NemotronHExporter(BaseComponentPipelineExporter):
    pipeline_kind = "LLM"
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
    ):
        self.config = MODELS[model_type]
        self.model_type = model_type
        self.int8 = int8
        self.quant_groups = quant_groups
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self):
        from .craft.specs import build_component_specs
        from .specs import build_runtime_specs

        return [*build_component_specs(cfg=self.config), *build_runtime_specs(model_dir=self.model_dir)]

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config, export_fn=self._export_craft_component, int8=self.int8, quant_groups=self.quant_groups
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _build_config(self, registry):
        return NemotronHConfigBuilder(
            model_dir=self.model_dir, output_dir=self.hmm_target_dir, config=self.config, registry=registry
        ).build()

    def _pipeline_title(self):
        return f"LLM: {self.model_type}"


def create_exporter(model_type: str, **kwargs) -> NemotronHExporter:
    return NemotronHExporter(model_type, **kwargs)
