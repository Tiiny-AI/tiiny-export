"""Orchestrate the Muse Glimmer 1.5 Craft bundles."""

from dataclasses import replace
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter

from .config_builder import add_draft_config, add_vision_config
from .craft.specs import build_component_specs, build_groups
from .specs import DEFAULT_CONTEXT, MODELS, parse_context, parse_vision_patch_capacity


class MuseGlimmerExporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        context_length: int | str = DEFAULT_CONTEXT,
        dflash2: str | None = None,
        vision_patch_capacity: int | str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
    ):
        if dflash2 is not None:
            path = Path(dflash2).expanduser().resolve()
            if not (path / "config.json").is_file() or not (path / "model.safetensors").is_file():
                raise ValueError(
                    "--dflash2 requires an assistant directory containing config.json and model.safetensors"
                )
            dflash2 = str(path)
        super().__init__(
            model_type,
            config=replace(
                MODELS[model_type],
                context_length=parse_context(context_length),
                dflash2=dflash2,
                vision_patch_capacity=parse_vision_patch_capacity(vision_patch_capacity),
            ),
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
            model_dir=model_dir,
            int8=int8,
            quant_groups=quant_groups,
        )

    def _build_component_specs(self):
        return build_component_specs(self.config)

    def _build_craft_groups(self):
        return build_groups(
            self.config,
            vision_fn=self._vision,
            text_fn=self._text,
            assistant_fn=self._assistant,
            int8=self.int8,
            quant_groups=self.quant_groups,
        )

    def _text(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _assistant(self, **params):
        from .craft.export import export_assistant_bundle

        return export_assistant_bundle(**params)

    def _vision(self, **params):
        from .craft.export import export_vision_craft_bundle

        return export_vision_craft_bundle(**params)

    def _build_config(self, registry):
        config = super()._build_config(registry)
        add_vision_config(config, self.config, registry, self._relative_path)
        config["weight_manifests"] = self._weight_manifests(registry, ("llm", "vision_encoder"))
        if self.config.dflash2:
            add_draft_config(config, registry, self._relative_path)
        return config


def create_exporter(model_type: str, **kwargs):
    return MuseGlimmerExporter(model_type, **kwargs)
