"""Pipeline orchestration for parakeet-tdt-0.6b-v3."""

from __future__ import annotations

import os
from typing import Callable

from tiiny_export.core.progress import ProgressPrinter
from tiiny_export.exporters.asr.parakeet_tdt.config_builder import ParakeetTDTConfigBuilder
from tiiny_export.exporters.asr.parakeet_tdt.craft.specs import (
    build_component_specs,
    build_groups,
    quantization_options,
)
from tiiny_export.exporters.asr.parakeet_tdt.specs import (
    EMBEDDING_ASSET,
    MODELS,
    RUNTIME_ASSET_DIRNAME,
    TOKENIZER_ASSETS,
)
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup


progress = ProgressPrinter(__name__)

COMPONENT_DIRS = {
    "mel_frontend": "mel",
    "encoder": "encoder",
    "decoder_joint": "decoder_joint",
}


class ParakeetTDTExporter(BaseComponentPipelineExporter):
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
            raise ValueError(f"Parakeet-TDT only supports backend='craft', got {backend!r}")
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
        return os.path.join(self.work_dir, f"{self.model_name}-{COMPONENT_DIRS.get(spec.name, spec.name)}")

    def _pipeline_title(self) -> str:
        return f"ASR transducer: {self.model_type}"

    def _stage_runtime_assets(self) -> None:
        """Materialise the embedding table and vocabularies for the package."""
        import shutil

        import safetensors.torch

        from tiiny_export.exporters.asr.parakeet_tdt.assets import extract_embedding, extract_vocab_assets

        staging = os.path.join(self.work_dir, RUNTIME_ASSET_DIRNAME)
        os.makedirs(staging, exist_ok=True)

        embedding = extract_embedding(self.model_dir)
        safetensors.torch.save_file(
            {"weight": embedding.contiguous()},
            os.path.join(staging, EMBEDDING_ASSET),
        )
        progress.print(f"      [green]✓[/green] Write embedding asset: {EMBEDDING_ASSET}")

        extracted = extract_vocab_assets(self.model_dir, staging)
        for role, target in TOKENIZER_ASSETS.items():
            destination = os.path.join(staging, target)
            if os.path.abspath(extracted[role]) != os.path.abspath(destination):
                shutil.copy2(extracted[role], destination)
            progress.print(f"      [dim]· staged tokenizer {role} -> {target}[/dim]")

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._stage_runtime_assets]

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        return ParakeetTDTConfigBuilder(
            model_name=self.model_name,
            model_type=self.model_type,
            cfg=self.config,
            output_dir=self.hmm_target_dir,
            create_time=self._get_current_time(),
        ).build(artifact_registry=registry)


def create_exporter(model_type: str, **kwargs) -> ParakeetTDTExporter:
    return ParakeetTDTExporter(model_type, **kwargs)
