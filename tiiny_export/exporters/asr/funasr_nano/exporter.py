from __future__ import annotations

import os
from typing import Callable

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.asr.funasr_nano.config_builder import FunASRConfigBuilder
from tiiny_export.exporters.asr.funasr_nano.craft.specs import (
    build_component_specs,
    build_groups,
    export_runtime_assets,
    quantization_options,
)
from tiiny_export.exporters.asr.funasr_nano.specs import MODELS
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup


class FunASRExporter(BaseComponentPipelineExporter):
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
            raise ValueError(f"FunASR-Nano only supports backend='craft', got {backend!r}")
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
        self.llm_model_dir = os.path.join(self.model_dir, "Qwen3-0.6B")

    def _build_component_specs(self) -> list[ComponentSpec]:
        return build_component_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        return build_groups(
            self.config,
            weight_bits=self.weight_bits,
            act_bits=self.act_bits,
            quant_groups=self.quant_groups,
        )

    def _copy_embeddings(self) -> None:
        export_runtime_assets(self.model_dir, self.hmm_target_dir)

    def _copy_tokenizer(self) -> None:
        target_model_dir = os.path.join(self.hmm_target_dir, self.model_name)
        copy_tokenizer_files(self.model_dir, target_model_dir)
        target_llm_model_dir = os.path.join(self.hmm_target_dir, "Qwen3-0.6B")
        copy_tokenizer_files(self.llm_model_dir, target_llm_model_dir)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return FunASRConfigBuilder(
            model_name=self.model_name,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            create_time=self._get_current_time(),
        ).build(artifact_registry=registry)

    def _pipeline_title(self) -> str:
        return f"ASR: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_embeddings, self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs) -> FunASRExporter:
    return FunASRExporter(model_type, **kwargs)
