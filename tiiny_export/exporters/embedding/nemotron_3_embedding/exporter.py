"""Component-pipeline exporter for Nemotron 3 Embed."""

from __future__ import annotations

import os

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec
from tiiny_export.exporters.common.text_exporter import BaseTextEmbeddingExporter
from tiiny_export.exporters.embedding.nemotron_3_embedding.specs import MODELS


class Nemotron3EmbeddingExporter(BaseTextEmbeddingExporter):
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
            config=MODELS[model_type],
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
            self.config, export_fn=self._export_craft_component, int8=self.int8, quant_groups=self.quant_groups
        )

    def _export_craft_component(self, **params):
        from .craft.export import export_craft_bundle

        return export_craft_bundle(**params)

    def _hmm_path_for_bucket(self, registry: ArtifactRegistry, sequence_length: int) -> str:
        path = registry.get_hmm(self.stage_name, sequence_length)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {self.stage_name}[{sequence_length}]")
        if os.path.isabs(path):
            return os.path.relpath(path, self.hmm_target_dir)
        return path

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        sequence_lengths = tuple(self.config.input_sequence_lengths)
        hmm_paths = {
            str(sequence_length): self._hmm_path_for_bucket(registry, sequence_length)
            for sequence_length in sequence_lengths
        }
        default_sequence_length = max(sequence_lengths)
        weight_manifests = self._weight_manifests(registry, (self.stage_name,))
        if not weight_manifests or registry.get_craft_component(self.stage_name) is None:
            raise RuntimeError(f"Missing compiled Craft component: {self.stage_name}")
        ports_paths: dict[str, str] = {}
        for sequence_length in sequence_lengths:
            port_path = registry.get_craft_port(self.stage_name, sequence_length)
            if port_path is None:
                raise RuntimeError(f"Missing Craft port metadata for {self.stage_name}[{sequence_length}]")
            ports_paths[str(sequence_length)] = self._relative_path(port_path)
        return {
            "model_name": self.model_name,
            "create_time": self._get_current_time(),
            "tokenizer_path": self.model_name,
            "hmm_model_path": hmm_paths[str(default_sequence_length)],
            "hmm_model_paths": hmm_paths,
            "token_embedding_path": self.config.embeddings["token_embedding.safetensors"],
            "prefill_length": default_sequence_length,
            "input_sequence_lengths": list(sequence_lengths),
            "max_embedding_length": default_sequence_length,
            "weight_manifests": weight_manifests,
            "backend": "craft",
            "prefill_ports_path": ports_paths[str(default_sequence_length)],
            "hmm_ports_paths": ports_paths,
        }


def create_exporter(model_type: str, **kwargs) -> Nemotron3EmbeddingExporter:
    return Nemotron3EmbeddingExporter(model_type, **kwargs)
