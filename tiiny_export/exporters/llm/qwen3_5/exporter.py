"""Component-pipeline exporter for Qwen3.5."""

from __future__ import annotations

from typing import Callable

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextLLMExporter
from tiiny_export.exporters.llm.qwen3_5.config_builder import Qwen3_5ConfigBuilder
from tiiny_export.exporters.llm.qwen3_5.specs import MODELS


class Qwen3_5Exporter(BaseTextLLMExporter):
    pipeline_kind = "VLM"
    model_configs = MODELS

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
            config=self.model_configs[model_type],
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

    def _copy_tokenizer(self) -> None:
        from .assets import validate_tokenizer_files

        validate_tokenizer_files(self.model_dir)
        super()._copy_tokenizer()

    def _write_generation_config(self) -> None:
        from tiiny_export.exporters.llm.qwen3_5.assets import write_generation_config

        write_generation_config(
            output_dir=self.hmm_target_dir,
            model_name=self.model_name,
            transformers_version=self.config.generation_transformers_version,
        )

    def _build_text_config(self, registry: ArtifactRegistry) -> dict:
        if not self.config.mtp_enabled:
            return super()._build_config(registry)
        prefill_seq_len = max(self.config.input_sequence_lengths)
        decode_seq_len = min(self.config.input_sequence_lengths)
        verify_seq_len = self.config.verify_sequence_length
        if verify_seq_len not in self.config.input_sequence_lengths:
            raise RuntimeError(
                f"MTP verify length {verify_seq_len} must appear in input_sequence_lengths "
                f"{self.config.input_sequence_lengths!r}"
            )
        config = {
            "model_name": self.model_name,
            "tokenizer_dir": self.model_name,
            "context_length": self.config.context_length,
            "prefill_length": prefill_seq_len,
            "num_layers": self.config.llm_layers,
            "input_sequence_lengths": self.config.input_sequence_lengths,
            "prefill_path": self._hmm_path(registry, prefill_seq_len),
            "verify_path": self._hmm_path(registry, verify_seq_len),
            "decode_path": self._hmm_path(registry, decode_seq_len),
            "embedding_path": self.config.embeddings["token_embedding.safetensors"],
        }
        weight_manifests = self._weight_manifests(registry, (self.stage_name, "mtp"))
        if (
            not weight_manifests
            or registry.get_craft_component(self.stage_name) is None
            or registry.get_craft_component("mtp") is None
        ):
            raise RuntimeError("Missing compiled Craft llm/mtp component")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", prefill_seq_len), ("verify", verify_seq_len), ("decode", decode_seq_len)):
            port_path = registry.get_craft_port(self.stage_name, length)
            if port_path is None:
                raise RuntimeError(f"Missing Craft {mode} port metadata for {self.stage_name}[{length}]")
            config[f"{mode}_ports_path"] = self._relative_path(port_path)
        return config

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return Qwen3_5ConfigBuilder(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry, text_config=self._build_text_config(registry))

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer, self._write_generation_config]


def create_exporter(model_type: str, **kwargs) -> Qwen3_5Exporter:
    return Qwen3_5Exporter(model_type, **kwargs)
