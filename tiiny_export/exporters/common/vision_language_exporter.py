"""Component-pipeline helpers for vision-language style exporters."""

from __future__ import annotations

import os
from typing import Any, Callable

from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec


class BaseVisionLanguageExporter(BaseComponentPipelineExporter):
    """Common two-stage vision encoder + LLM exporter."""

    vision_stage_name = "vision_encoder"
    llm_stage_name = "llm"
    pipeline_kind = "VLM"
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        config: Any,
        project_root: str,
        work_dir: str,
        output_dir: str,
        model_dir: str | None = None,
        int8: bool = False,
        quant_groups: dict | None = None,
    ) -> None:
        self.config = config
        self.model_type = model_type
        self.int8 = int8
        self.quant_groups = quant_groups
        super().__init__(
            model_dir=model_dir or self.config.model_dir,
            project_root=project_root,
            work_dir=work_dir,
            output_dir=output_dir,
        )

    def _component_model_name(self, spec: ComponentSpec) -> str:
        del spec
        return self.model_name

    def _component_output_dir(self, spec: ComponentSpec) -> str:
        return os.path.join(self.work_dir, f"{self.model_name}-{spec.name}")

    def _copy_tokenizer(self) -> None:
        self._copy_model_tokenizer()

    def _artifact_hmm_path(self, registry: ArtifactRegistry, component: str, key: Any) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        if os.path.isabs(path):
            return os.path.relpath(path, self.hmm_target_dir)
        return path

    def _vision_hmm_path(self, registry: ArtifactRegistry, image_size: str) -> str:
        return self._artifact_hmm_path(registry, self.vision_stage_name, image_size)

    def _llm_hmm_path(self, registry: ArtifactRegistry, seq_len: int) -> str:
        return self._artifact_hmm_path(registry, self.llm_stage_name, seq_len)

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer]

    def _pipeline_title(self) -> str:
        return f"{self.pipeline_kind}: {self.model_type}"
