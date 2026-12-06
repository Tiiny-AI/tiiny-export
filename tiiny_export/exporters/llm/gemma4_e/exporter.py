"""Component-pipeline exporter for Gemma 4 E-series."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.gemma4_e.config_builder import Gemma4ConfigBuilder
from tiiny_export.exporters.llm.gemma4_e.specs import MODELS


class Gemma4Exporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"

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

        return build_component_specs(cfg=self.config)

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
        config = Gemma4ConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            model_dir=self.model_dir,
        ).build(artifact_registry=registry)
        components = (self.stage_name, "vision_encoder") if self.model_dir is not None else (self.stage_name,)
        weight_manifests = self._weight_manifests(registry, components)
        if self.stage_name not in weight_manifests or registry.get_craft_component("llm") is None:
            raise RuntimeError("missing native Gemma4-E text component")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", max(self.config.input_sequence_lengths)), ("decode", 1)):
            path = registry.get_craft_port("llm", length)
            if path is None:
                raise RuntimeError(f"missing native Gemma4-E {mode} port metadata")
            config[f"{mode}_ports_path"] = self._relative_path(path)
        return config


def create_exporter(model_type: str, **kwargs) -> Gemma4Exporter:
    return Gemma4Exporter(model_type, **kwargs)
