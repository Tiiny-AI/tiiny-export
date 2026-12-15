from __future__ import annotations

import os
from typing import Callable

from tiiny_export.core.postprocess import copy_embedding_files
from tiiny_export.core.progress import ProgressPrinter
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, AssetSpec, ComponentSpec
from tiiny_export.exporters.tts.voxcpm2.config_builder import VoxCPM2ConfigBuilder
from tiiny_export.exporters.tts.voxcpm2.craft.specs import (
    build_component_specs,
    build_groups,
    export_runtime_assets,
    quantization_options,
)
from tiiny_export.exporters.tts.voxcpm2.specs import MODELS


progress = ProgressPrinter(__name__)


class VoxCPM2Exporter(BaseComponentPipelineExporter):
    """Spec-driven VoxCPM2 exporter orchestration."""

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
        keep_all_logits: bool = False,
        quant_groups: dict | None = None,
        **_kwargs,
    ) -> None:
        if weight_bits is None and int8:
            weight_bits = 8
        quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
        self.config = MODELS[model_type]
        self.model_type = model_type
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.quant_groups = quant_groups
        del keep_all_logits

        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        asset_dir = os.path.abspath(os.path.join(self.work_dir, self.model_name))
        return build_component_specs(self.config, asset_dir=asset_dir)

    def _build_craft_groups(self):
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
        del spec
        return os.path.join(self.work_dir, self.model_name)

    def _copy_embeddings(self) -> None:
        component_output_dir = os.path.join(self.work_dir, self.model_name)
        embeddings_to_copy: dict[str, str] = {}
        for src_name, dst_name in self.config.embeddings.items():
            src_path = os.path.join(component_output_dir, src_name)
            if os.path.isfile(src_path):
                embeddings_to_copy[src_path] = dst_name
            elif not os.path.isfile(os.path.join(self.hmm_target_dir, dst_name)):
                raise FileNotFoundError(f"Required Base LM embedding not found: {src_path}")

        if embeddings_to_copy:
            copy_embedding_files(embeddings_to_copy, self.hmm_target_dir)

    def _copy_component_asset(self, asset: AssetSpec) -> None:
        source = asset.source_name
        if not os.path.isabs(source):
            source = os.path.join(self.work_dir, source)
        # Repackaging may reuse assets already copied before work-directory cleanup.
        if not os.path.isfile(source) and os.path.isfile(os.path.join(self.hmm_target_dir, asset.target_name)):
            return
        super()._copy_component_asset(asset)

    def _copy_tokenizer(self) -> None:
        for filename in ("config.json", "tokenizer.json"):
            path = os.path.join(self.model_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Required VoxCPM2 tokenizer asset not found: {path}")
        self._copy_model_tokenizer(target_name=self.model_name)

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        if len(self.config.input_sequence_lengths) != 2:
            progress.warning(
                "Unexpected input_sequence_lengths length: %d, config.json may be incorrect",
                len(self.config.input_sequence_lengths),
            )
        return VoxCPM2ConfigBuilder(
            self.model_type,
            output_dir=self.hmm_target_dir,
            tokenizer_dir=self.model_name,
        ).build(
            artifact_registry=registry,
        )

    def _pipeline_title(self) -> str:
        return f"VoxCPM2: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        def save_runtime_assets() -> None:
            export_runtime_assets(self.model_dir, os.path.join(self.work_dir, self.model_name))

        return [save_runtime_assets, self._copy_embeddings, self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs) -> VoxCPM2Exporter:
    return VoxCPM2Exporter(model_type, **kwargs)
