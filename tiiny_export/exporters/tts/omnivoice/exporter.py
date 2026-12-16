from pathlib import Path

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter

from .config_builder import build_config
from .craft.specs import build_component_specs, build_groups, quantization_options
from .specs import DEFAULT_MODEL_DIR, MODEL_TYPE, PACKAGE_NAME, RUNTIME_FILES


class OmniVoiceExporter(BaseComponentPipelineExporter):
    config_runtime_dependencies = RUNTIME_FILES

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        quant_groups=None,
        **_kwargs,
    ):
        if model_type != MODEL_TYPE:
            raise ValueError(f"Unsupported model type: {model_type}")
        if weight_bits is None and int8:
            weight_bits = 8
        quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
        super().__init__(
            model_dir=model_dir or DEFAULT_MODEL_DIR,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )
        self.model_type = model_type
        self.model_name = PACKAGE_NAME
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.set_output_name(PACKAGE_NAME)

    def _build_component_specs(self):
        asset_dir = str(Path(self.work_dir) / "omnivoice_assets")
        return build_component_specs(self.model_dir, asset_dir)

    def _build_craft_groups(self):
        return build_groups(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _pipeline_title(self):
        return "OmniVoice"

    def _build_config(self, registry):
        return build_config(registry, self.hmm_target_dir)

    def _build_model_post_steps(self):
        from .assets import export_runtime_assets

        def save_assets():
            export_runtime_assets(self.model_dir, str(Path(self.work_dir) / "omnivoice_assets"))

        return [save_assets]


def create_exporter(model_type: str, **kwargs):
    return OmniVoiceExporter(model_type, **kwargs)
