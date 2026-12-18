"""Component-pipeline exporter for Nemotron-3.5-Transcribe."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup

from .config_builder import build_config
from .craft.specs import build_component_specs, build_groups, quantization_options
from .specs import MODELS


class TranscribeExporter(BaseComponentPipelineExporter):
    pipeline_kind = "ASR"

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
            raise ValueError(f"Nemotron-3.5-Transcribe only supports backend='craft', got {backend!r}")
        self.model_type = model_type
        self.config = MODELS[model_type]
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

    def _copy_runtime_assets(self) -> None:
        from .assets import save_runtime_assets

        save_runtime_assets(self.model_dir, self.work_dir)
        tokenizer_dir = Path(self.hmm_target_dir) / self.model_name
        copy_tokenizer_files(self.model_dir, str(tokenizer_dir))
        for name in (
            "processor_config.json",
            "generation_config.json",
            "chat_template.jinja",
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
            "licenses",
        ):
            source, target = Path(self.model_dir) / name, tokenizer_dir / name
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            elif source.exists():
                shutil.copy2(source, target)

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_runtime_assets]

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return build_config(
            model_name=self.model_name,
            model_dir=self.model_dir,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            artifact_registry=registry,
        )


def create_exporter(model_type: str, **kwargs) -> TranscribeExporter:
    return TranscribeExporter(model_type, **kwargs)
