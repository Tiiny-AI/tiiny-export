from __future__ import annotations

import os
from typing import Callable

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import (
    ArtifactRegistry,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.tts.qwen3_tts.config_builder import Qwen3TTSConfigBuilder
from tiiny_export.exporters.tts.qwen3_tts.craft.specs import (
    build_component_specs as build_craft_component_specs,
)
from tiiny_export.exporters.tts.qwen3_tts.craft.specs import build_groups as build_craft_groups
from tiiny_export.exporters.tts.qwen3_tts.craft.specs import export_runtime_assets
from tiiny_export.exporters.tts.qwen3_tts.specs import MODELS


class Qwen3TTSExporter(BaseComponentPipelineExporter):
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
        **_kwargs,
    ) -> None:
        self.config = MODELS[model_type]
        self.model_type = model_type
        if weight_bits is None and int8:
            weight_bits = 8
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups

        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

        self.tokenizer_dir = os.path.join(self.model_dir, "speech_tokenizer")

    def _build_component_specs(self) -> list[ComponentSpec]:
        return build_craft_component_specs(self.config, tokenizer_dir=self.tokenizer_dir)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        return build_craft_groups(
            self.config,
            model_type=self.model_type,
            tokenizer_dir=self.tokenizer_dir,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        names = {
            "talker": "Talker",
            "codec_predictor": "CodecPredictor-merged",
            "tokenizer_decoder": "Tokenizer-Decoder",
            "tokenizer_encoder": "Tokenizer-Encoder",
            "tokenizer_decoder_postprocessor": "Tokenizer-Decoder-Postprocessor",
            "tokenizer_encoder_cpu": "Tokenizer-Encoder-CPU",
            "tokenizer_encoder_head_cpu": "Tokenizer-Encoder-CPU",
            "speaker_embedding_cpu": "SpeakerEmbedding-CPU",
        }
        return os.path.join(self.work_dir, f"{self.model_name}-{names.get(spec.name, spec.name)}")

    def _copy_embeddings(self) -> None:
        export_runtime_assets(self.model_dir, self.tokenizer_dir, self.hmm_target_dir, self.config)

    def _copy_tokenizer(self) -> None:
        target_model_dir = os.path.join(self.hmm_target_dir, self.model_name)
        target_tokenizer_dir = os.path.join(target_model_dir, "speech_tokenizer")
        copy_tokenizer_files(self.model_dir, target_model_dir)
        copy_tokenizer_files(self.tokenizer_dir, target_tokenizer_dir)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return Qwen3TTSConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
        ).build(artifact_registry=registry)

    def _pipeline_title(self) -> str:
        return f"Qwen3-TTS: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_embeddings, self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs) -> Qwen3TTSExporter:
    return Qwen3TTSExporter(model_type, **kwargs)
