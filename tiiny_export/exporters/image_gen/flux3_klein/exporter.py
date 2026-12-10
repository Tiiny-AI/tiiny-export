"""FLUX 3 component orchestration and runtime package assembly."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, AssetSpec, ComponentSpec, CraftBuildGroup

from .config_builder import Flux3ConfigBuilder
from .specs import MODELS, Flux3Config


class Flux3Exporter(BaseComponentPipelineExporter):
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> None:
        if "split_transformer" in kwargs:
            raise TypeError("split_transformer has been removed; FLUX 3 uses compact split DiT exclusively")
        self.model_type = model_type
        self.config: Flux3Config = MODELS[model_type]
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        from .craft.specs import quantization_options

        quantization_options(int8=self.int8, quant_groups=self.quant_groups)
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _build_component_specs(self) -> list[ComponentSpec]:
        from .craft.specs import build_component_specs as build_craft_specs

        specs = build_craft_specs(self.config)
        assets = (
            AssetSpec(
                os.path.abspath(os.path.join(self.model_dir, "config.json")),
                "source_model_config.json",
                required=True,
            ),
            AssetSpec(
                os.path.abspath(os.path.join(self.model_dir, "LICENSE.md")),
                "LICENSE.flux3-model.md",
                required=True,
            ),
            AssetSpec(
                os.path.abspath(os.path.join(self.model_dir, "text_encoder", "LICENSE")),
                "tokenizer/LICENSE",
                required=True,
            ),
        )
        return [replace(spec, assets=assets) if spec.kind == "runtime" else spec for spec in specs]

    def _build_craft_groups(self) -> list[CraftBuildGroup]:
        from .craft.specs import build_groups

        return build_groups(self.config, int8=self.int8, quant_groups=self.quant_groups)

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return os.path.join(self.work_dir, f"{self.model_name}-{spec.name.replace('_', '-')}")

    def _copy_tokenizer(self) -> None:
        source = os.path.join(self.model_dir, "text_encoder")
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.json"):
            if not os.path.isfile(os.path.join(source, name)):
                raise FileNotFoundError(f"Missing required text asset: {os.path.join(source, name)}")
        copy_tokenizer_files(source, os.path.join(self.hmm_target_dir, "tokenizer"))

    def _build_config(self, registry: ArtifactRegistry) -> dict[str, Any]:
        return Flux3ConfigBuilder(self.model_type, output_dir=self.hmm_target_dir).build(
            artifact_registry=registry, model_name=self.model_name
        )

    def _pipeline_title(self) -> str:
        return f"ImageGen: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer]


def create_exporter(model_type: str, **kwargs: Any) -> Flux3Exporter:
    return Flux3Exporter(model_type, **kwargs)
