"""Component-pipeline exporter for Qwen3 MoE."""

from __future__ import annotations

from tiiny_export.exporters.base_exporter import BaseExporter
from tiiny_export.exporters.common.component_spec import ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.qwen3_moe.specs import MODELS


class Qwen3MoeExporter(BaseTextLLMExporter):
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

        return build_component_specs(self.config)

    def _build_craft_groups(self):
        from .craft.specs import build_groups

        return build_groups(
            self.config, export_fn=self._export_craft_component, int8=self.int8, quant_groups=self.quant_groups
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)


def create_exporter(model_type: str, **kwargs) -> BaseExporter:
    return Qwen3MoeExporter(model_type, **kwargs)
