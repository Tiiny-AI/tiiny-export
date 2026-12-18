"""Top-level exporter for Whisper-large-v3-turbo."""

from __future__ import annotations

import os
from typing import Callable

from tiiny_export.exporters.asr.whisper_large_v3_turbo.config_builder import WhisperConfigBuilder
from tiiny_export.exporters.asr.whisper_large_v3_turbo.craft.specs import (
    build_component_specs,
    build_groups,
    export_runtime_assets,
    quantization_options,
)
from tiiny_export.exporters.asr.whisper_large_v3_turbo.specs import MODELS
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup


class WhisperExporter(BaseComponentPipelineExporter):
    config_runtime_dependencies = ("config.json", "generation_config.json", "preprocessor_config.json")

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
        quant_groups: dict | None = None,
        backend: str = "craft",
        **_kwargs,
    ) -> None:
        if backend != "craft":
            raise ValueError(f"Whisper only supports backend='craft', got {backend!r}")
        self.config = MODELS[model_type]
        self.model_type = model_type
        if weight_bits is None and int8:
            weight_bits = 8
        quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        self.backend = backend

        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        return build_component_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        return build_groups(
            self.config,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        names = {
            "encoder_conv": "audio-encoder-conv",
            "encoder": "audio-encoder",
            "decoder": "whisper-decoder",
        }
        return os.path.join(self.work_dir, f"{self.model_name}-{names.get(spec.name, spec.name)}")

    def _copy_embeddings(self) -> None:
        export_runtime_assets(self.model_dir, self.hmm_target_dir)

    def _copy_tokenizer(self) -> None:
        self._copy_model_tokenizer()

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return WhisperConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            create_time=self._get_current_time(),
            model_dir=self.model_dir,
        ).build(artifact_registry=registry)

    def _pipeline_title(self) -> str:
        return f"ASR: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_embeddings, self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs) -> WhisperExporter:
    return WhisperExporter(model_type, **kwargs)
