"""Component-pipeline Craft exporter for Unlimited-SVG."""

from __future__ import annotations

from collections.abc import Callable

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.ocr.unlimited_svg.config_builder import UnlimitedSVGConfigBuilder
from tiiny_export.exporters.ocr.unlimited_svg.specs import MODELS


class UnlimitedSVGExporter(BaseComponentPipelineExporter):
    pipeline_kind = "OCR"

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

    def _component_model_name(self, spec: ComponentSpec) -> str:
        """Name artifacts after the checkpoint directory."""
        del spec
        return self.model_name

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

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

    def _copy_tokenizer(self) -> None:
        self._copy_model_tokenizer()

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return UnlimitedSVGConfigBuilder(
            model_name=self.model_name,
            model_type=self.model_type,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            create_time=self._get_current_time(),
        ).build(artifact_registry=registry)

    def _build_model_post_steps(self, not_strip: bool) -> list[Callable[[], None]]:
        del not_strip
        return [self._copy_tokenizer]

    def _pipeline_title(self) -> str:
        return f"Unlimited-SVG: {self.model_type}"


def create_exporter(model_type: str, **kwargs) -> UnlimitedSVGExporter:
    return UnlimitedSVGExporter(model_type, **kwargs)
