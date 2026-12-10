"""MOSS Image Base/SFT component export and packaging."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer
from transformers.utils.hub import cached_file

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec, CraftBuildGroup

from .config_builder import MOSSImageConfigBuilder
from .specs import MODELS, parse_size


class MOSSImageExporter(BaseComponentPipelineExporter):
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        weight_bits: int | None = None,
        int8: bool = False,
        image_sizes: Sequence[str] | None = None,
        joint_lengths: Sequence[int] | None = None,
        vae_tile_sizes: Sequence[str] | None = None,
        quant_groups: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        resolved_weight_bits = (8 if int8 else 4) if weight_bits is None else weight_bits
        if resolved_weight_bits not in (4, 8):
            raise ValueError("MOSS Image weight_bits must be 4 or 8")
        self.model_type = model_type
        self.quant_groups = quant_groups
        updates: dict[str, Any] = {"weight_bits": resolved_weight_bits}
        if image_sizes is not None:
            sizes = tuple(image_sizes)
            if not sizes:
                raise ValueError("image_sizes must contain at least one size")
            width, height = parse_size(sizes[0])
            updates.update(image_sizes=sizes, width=width, height=height)
        if joint_lengths is not None:
            updates["joint_lengths"] = tuple(sorted(set(joint_lengths)))
        if vae_tile_sizes is not None:
            updates["vae_tile_sizes"] = tuple(vae_tile_sizes)
        self.config = replace(MODELS[model_type], **updates)
        self.int8 = resolved_weight_bits == 8
        from .craft.specs import quantization_options

        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        root = Path(work_dir).resolve()
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=str(root),
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs

        return build_component_specs(self.config)

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        from .craft.specs import build_groups

        return build_groups(self.config, int8=self.int8, quant_groups=self.quant_groups)

    def _component_model_name(self, spec: ComponentSpec) -> str:
        return "moss_image_shared" if spec.name in ("text_encoder", "vae") else self.model_type

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return str(Path(self.work_dir) / f"{self.model_name}_{spec.name}")

    def _copy_runtime_assets(self) -> None:
        destination = Path(self.hmm_target_dir)
        license_path = cached_file(
            self.model_dir, "LICENSE", _raise_exceptions_for_missing_entries=self._require_complete_config
        )
        if license_path is not None:
            shutil.copy2(license_path, destination / "LICENSE")
        if Path(self.model_dir).is_dir():
            shutil.copytree(Path(self.model_dir) / "tokenizer", destination / "tokenizer", dirs_exist_ok=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir, subfolder="tokenizer")
            tokenizer.save_pretrained(destination / "tokenizer")

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_runtime_assets]

    def _build_config(self, registry: ArtifactRegistry) -> dict[str, Any]:
        return MOSSImageConfigBuilder(self.model_type, self.config, registry, self.hmm_target_dir).build()

    def _pipeline_title(self) -> str:
        return f"MOSS Image INT{self.config.weight_bits}: {self.model_type}"


def create_exporter(model_type: str, **kwargs: Any) -> MOSSImageExporter:
    return MOSSImageExporter(model_type, **kwargs)
