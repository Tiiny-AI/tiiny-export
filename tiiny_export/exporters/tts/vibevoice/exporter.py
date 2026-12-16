"""VibeVoice component export, compilation and runtime package orchestration."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter

from .config_builder import build_config
from .craft.specs import build_component_specs, build_groups, write_codec_metadata
from .specs import COMPONENT_DIRS, DEFAULT_MODEL_DIR, MODEL_TYPE, OUTPUT_NAME, PACKAGE_NAME


class VibeVoiceExporter(BaseComponentPipelineExporter):
    def __init__(
        self,
        model_type,
        *,
        project_root,
        work_dir,
        output_dir,
        model_dir=None,
        int8=False,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        keep_all_logits=False,
        quant_groups=None,
        **_kwargs,
    ):
        if model_type != MODEL_TYPE:
            raise ValueError(f"Unsupported model type: {model_type}")
        if keep_all_logits:
            raise ValueError("VibeVoice supports last-token logits only")
        if weight_bits is None and int8:
            weight_bits = 8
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
        self.set_output_name(OUTPUT_NAME)

    def _build_component_specs(self):
        return build_component_specs(self.work_dir)

    def _build_craft_groups(self):
        return build_groups(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _component_output_dir(self, spec):
        return str(Path(self.work_dir) / "vibevoice" / COMPONENT_DIRS.get(spec.name, spec.name))

    def _build_config(self, registry):
        return build_config(registry, self.hmm_target_dir)

    def _copy_codec_metadata(self):
        write_codec_metadata(self.model_dir, self.hmm_target_dir)

    def _copy_model_assets(self):
        from .assets import export_runtime_assets

        required = (
            "embeddings.safetensors",
            "tokenizer/tokenizer.json",
            "metadata/config.json",
            "metadata/preprocessor_config.json",
            "metadata/latent_normalization.json",
            "metadata/special_tokens.json",
        )
        if not all((Path(self.hmm_target_dir) / name).is_file() for name in required):
            export_runtime_assets(self.model_dir, self.hmm_target_dir)

    def _build_model_post_steps(self):
        return [self._copy_codec_metadata, self._copy_model_assets]

    def _pipeline_title(self):
        return "VibeVoice-1.5B export"


def create_exporter(model_type: str, **kwargs) -> VibeVoiceExporter:
    return VibeVoiceExporter(model_type, **kwargs)
