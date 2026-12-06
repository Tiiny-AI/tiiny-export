"""Component-pipeline exporter for GPT-OSS."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.gpt_oss.config_builder import GptOssConfigBuilder
from tiiny_export.exporters.llm.gpt_oss.specs import MODELS


class GptOssExporter(BaseTextLLMExporter):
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

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        config = GptOssConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry)
        weight_manifests = self._weight_manifests(registry, ("llm",))
        if not weight_manifests or registry.get_craft_component("llm") is None:
            raise RuntimeError("missing compiled GPT-OSS Craft component")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", max(self.config.input_sequence_lengths)), ("decode", 1)):
            path = registry.get_craft_port("llm", length)
            if path is None:
                raise RuntimeError(f"missing GPT-OSS Craft {mode} port metadata")
            config[f"{mode}_ports_path"] = self._relative_path(path)
        return config


def create_exporter(model_type: str, **kwargs) -> GptOssExporter:
    return GptOssExporter(model_type, **kwargs)
