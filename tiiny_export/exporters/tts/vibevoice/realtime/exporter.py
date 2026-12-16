"""Spec-driven Realtime export, component-wise extraction and runtime asset packaging."""

from pathlib import Path

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter

from .config_builder import build_config
from .craft.specs import build_component_specs, build_groups, write_decoder_metadata
from .specs import DEFAULT_MODEL_DIR, MODEL_TYPE, OUTPUT_NAME, TEXT_KEY_TARGET


class VibeVoiceRealtimeExporter(BaseComponentPipelineExporter):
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
        quant_groups=None,
        keep_all_logits=False,
        **_kwargs,
    ):
        if model_type != MODEL_TYPE:
            raise ValueError(f"Unsupported model type: {model_type}")
        if keep_all_logits:
            raise ValueError("Realtime uses a binary EOS head only")
        if weight_bits is None and int8:
            weight_bits = 8
        super().__init__(
            model_dir=model_dir or DEFAULT_MODEL_DIR,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )
        self.model_type = model_type
        self.model_name = "VibeVoice-Realtime-0.5B"
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.set_output_name(OUTPUT_NAME)

    def _build_component_specs(self):
        return build_component_specs(self.work_dir)

    def _build_craft_groups(self):
        groups = build_groups(
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )
        # Persist the scaling used by this text model for later package-only runs.
        for group in groups:
            if group.name == "text_model":
                group.params["text_key_target"] = TEXT_KEY_TARGET
        return groups

    def _write_craft_codec_metadata(self):
        write_decoder_metadata(self.model_dir, self.hmm_target_dir)

    def _component_output_dir(self, spec):
        return str(Path(self.work_dir) / "vibevoice_realtime" / spec.name)

    def _build_config(self, registry):
        return build_config(registry, self.hmm_target_dir)

    def _copy_model_assets(self):
        from .assets import export_runtime_assets, export_voices

        root = Path(self.hmm_target_dir)
        text_model = self.artifact_registry.get_craft_component("text_model")
        target = text_model["request"].get("text_key_target") if text_model else None
        if not all(
            (root / name).is_file()
            for name in ("embeddings.safetensors", "tokenizer/tokenizer.json", "latent_normalization.json")
        ) or not list((root / "voices").glob("*.safetensors")):
            export_runtime_assets(
                self.model_dir, root, tokenizer_dir=getattr(self, "tokenizer_dir", None), text_key_target=target
            )
        else:
            export_voices(self.model_dir, root, text_key_target=target)

    def _build_model_post_steps(self):
        return [self._copy_model_assets, self._write_craft_codec_metadata]


def create_exporter(model_type, **kwargs):
    return VibeVoiceRealtimeExporter(model_type, **kwargs)
