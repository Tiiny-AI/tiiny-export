"""Component-pipeline exporters for simple text LLM and embedding models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from tiiny_export.core.postprocess import copy_tokenizer_files
from tiiny_export.exporters.common.component_pipeline import BaseComponentPipelineExporter
from tiiny_export.exporters.common.component_spec import ArtifactRegistry, ComponentSpec


@dataclass(frozen=True)
class TextLLMExporterConfig:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    llm_layers: int
    embeddings: dict[str, str]


@dataclass(frozen=True)
class TextEmbeddingExporterConfig:
    model_dir: str
    context_length: int
    input_sequence_length: int
    llm_layers: int
    hidden_size: int | None
    embeddings: dict[str, str]


class BaseTextLLMExporter(BaseComponentPipelineExporter):
    stage_name = "llm"
    pipeline_kind = "LLM"
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        config: TextLLMExporterConfig,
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
        """Name artifacts after the checkpoint directory."""
        del spec
        return self.model_name

    def _copy_tokenizer(self) -> None:
        copy_tokenizer_files(self.model_dir, os.path.join(self.hmm_target_dir, self.model_name))

    def _hmm_path(self, registry: ArtifactRegistry, key: int) -> str:
        path = registry.get_hmm(self.stage_name, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {self.stage_name}[{key}]")
        if os.path.isabs(path):
            return os.path.relpath(path, self.hmm_target_dir)
        return path

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        if len(self.config.input_sequence_lengths) != 2:
            raise RuntimeError(
                "Text LLM config requires exactly two sequence lengths (prefill/decode), "
                f"got {self.config.input_sequence_lengths!r}"
            )
        prefill_seq_len = max(self.config.input_sequence_lengths)
        decode_seq_len = min(self.config.input_sequence_lengths)
        config = {
            "model_name": self.model_name,
            "tokenizer_dir": self.model_name,
            "context_length": self.config.context_length,
            "prefill_length": prefill_seq_len,
            "num_layers": self.config.llm_layers,
            "input_sequence_lengths": self.config.input_sequence_lengths,
            "prefill_path": self._hmm_path(registry, prefill_seq_len),
            "decode_path": self._hmm_path(registry, decode_seq_len),
            "embedding_path": self.config.embeddings["token_embedding.safetensors"],
        }
        weight_manifests = self._weight_manifests(registry, (self.stage_name,))
        if not weight_manifests or registry.get_craft_component(self.stage_name) is None:
            raise RuntimeError(f"Missing compiled Craft component: {self.stage_name}")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", prefill_seq_len), ("decode", decode_seq_len)):
            port_path = registry.get_craft_port(self.stage_name, length)
            if port_path is None:
                raise RuntimeError(f"Missing Craft {mode} port metadata for {self.stage_name}[{length}]")
            config[f"{mode}_ports_path"] = self._relative_path(port_path)
        return config

    def _pipeline_title(self) -> str:
        return f"{self.pipeline_kind}: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer]


class BaseTextEmbeddingExporter(BaseComponentPipelineExporter):
    stage_name = "text_encoder"
    pipeline_kind = "Embedding"
    backend = "craft"

    def __init__(
        self,
        model_type: str,
        *,
        config: TextEmbeddingExporterConfig,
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
        """Name artifacts after the checkpoint directory."""
        del spec
        return self.model_name

    def _copy_tokenizer(self) -> None:
        copy_tokenizer_files(self.model_dir, os.path.join(self.hmm_target_dir, self.model_name))

    def _hmm_path(self, registry: ArtifactRegistry) -> str:
        key = self.config.input_sequence_length
        path = registry.get_hmm(self.stage_name, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {self.stage_name}[{key}]")
        if os.path.isabs(path):
            return os.path.relpath(path, self.hmm_target_dir)
        return path

    def _build_config(self, registry: ArtifactRegistry) -> dict:
        config = {
            "model_name": self.model_name,
            "create_time": self._get_current_time(),
            "tokenizer_path": self.model_name,
            "hmm_model_path": self._hmm_path(registry),
            "token_embedding_path": self.config.embeddings["token_embedding.safetensors"],
            "prefill_length": self.config.input_sequence_length,
            "context_length": self.config.context_length,
        }
        weight_manifests = self._weight_manifests(registry, (self.stage_name,))
        if not weight_manifests or registry.get_craft_component(self.stage_name) is None:
            raise RuntimeError(f"Missing compiled Craft component: {self.stage_name}")
        port_path = registry.get_craft_port(self.stage_name, self.config.input_sequence_length)
        if port_path is None:
            raise RuntimeError(
                f"Missing Craft prefill port metadata for {self.stage_name}[{self.config.input_sequence_length}]"
            )
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        config["prefill_ports_path"] = self._relative_path(port_path)
        return config

    def _pipeline_title(self) -> str:
        return f"{self.pipeline_kind}: {self.model_type}"

    def _build_model_post_steps(self) -> list[Callable[[], None]]:
        return [self._copy_tokenizer]
