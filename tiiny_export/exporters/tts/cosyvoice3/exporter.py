"""Fun-CosyVoice3 RL component export and packaging orchestration."""

from pathlib import Path

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter

from .config_builder import build_config
from .craft.specs import build_component_specs, build_groups, quantization_options
from .specs import DEFAULT_MODEL_DIR, MODEL_TYPE


class CosyVoice3Exporter(BaseComponentPipelineExporter):
    config_runtime_dependencies = (
        "embeddings.safetensors",
        "nsf.safetensors",
        "tokenizer/vocab.json",
    )

    def __init__(
        self,
        model_type,
        *,
        model_dir=None,
        project_root,
        work_dir,
        output_dir,
        int8=False,
        weight_bits: int | None = None,
        act_bits: int | None = None,
        keep_all_logits=False,
        quant_groups=None,
        **_kwargs,
    ):
        if model_type != MODEL_TYPE:
            raise ValueError("Only CosyVoice3 RL is supported")
        if keep_all_logits:
            raise ValueError("CosyVoice3 RL exports last-position logits only")
        if weight_bits is None and int8:
            weight_bits = 8
        quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
        self.model_type = model_type
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        super().__init__(
            model_dir=model_dir or DEFAULT_MODEL_DIR,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self):
        return build_component_specs()

    def _build_craft_groups(self):
        return build_groups(
            model_type=self.model_type,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _component_output_dir(self, spec):
        return str(Path(self.work_dir) / self.model_name / spec.name)

    def _build_config(self, registry):
        return build_config(registry, self.hmm_target_dir)

    def _copy_runtime_assets(self):
        from .assets import export_assets

        export_assets(self.model_dir, self.hmm_target_dir)

    def _build_model_post_steps(self):
        steps = [self._copy_runtime_assets]
        if self._require_complete_config:
            steps.append(self._validate_required_artifacts)
        return steps


def create_exporter(model_type, **kwargs):
    return CosyVoice3Exporter(model_type, **kwargs)
