"""Runtime config.json builder utilities for exporter pipelines.

Provides a :class:`RuntimeConfigBuilder` that consumes an
:class:`ArtifactRegistry` and produces the ``config.json`` dictionary written
into the model output directory.  Subclasses override :meth:`build` to add
domain-specific fields (LLM embedding paths, VLM vision metadata, tiling
tables, codec stage graphs, etc.).
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from safetensors.torch import save_file as safetensors_save

from tiiny_export.exporters.common.component_spec import ArtifactRegistry


class RuntimeConfigBuilder:
    """Base class for building runtime ``config.json`` from artifact registry.

    Subclass and override :meth:`build` to produce a domain-specific config
    dict.  The returned dict typically contains:

    * ``hmm_paths`` or per-component path entries read from the registry
    * embedding / tokenizer asset references
    * model architecture parameters (hidden_size, num_layers, etc.)
    * tiling metadata, bucket tables, or codec stage graphs
    """

    def __init__(self, registry: ArtifactRegistry, output_dir: str) -> None:
        self._registry = registry
        self._output_dir = output_dir

    # -- subclasses override ------------------------------------------------

    def build(self) -> dict[str, Any]:
        """Return the ``config.json`` dict. Override in subclasses."""
        return {"artifacts": self._registry.to_dict()}

    # -- helpers ------------------------------------------------------------

    def _resolve_hmm_path(self, component: str, key: Any, default: str = "") -> str:
        """Return the config-relative HMM path for a component key."""
        path = self._registry.get_hmm(component, key) or default
        if os.path.isabs(path):
            path = os.path.relpath(path, self._output_dir)
        return path

    def _resolve_all_hmm_paths(self, component: str) -> dict[Any, str]:
        """Return all config-relative HMM paths for a component."""
        hmm_map = self._registry.get_hmm_map(component)
        return {
            k: os.path.relpath(v, self._output_dir) if os.path.isabs(v) else v
            for k, v in hmm_map.items()
        }

    def write_config(self, config: dict | None = None, filename: str = "config.json") -> str:
        """Write the built config to ``output_dir/filename``.

        Returns the absolute path to the written config file.
        """
        if config is None:
            config = self.build()
        path = os.path.join(self._output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=True)
        return path

    @staticmethod
    def write_safetensors(tensors: dict[str, torch.Tensor], output_path: str) -> None:
        """Save tensors as a safetensors file."""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        state = {k: v.contiguous().cpu() for k, v in tensors.items()}
        safetensors_save(state, output_path)

    @staticmethod
    def load_json(path: str) -> dict[str, Any]:
        """Read a JSON file. Convenience for reading source configs."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def extract_model_info(checkpoint_dir: str) -> dict[str, Any]:
        """Read ``config.json`` from a HuggingFace-style checkpoint directory.

        Returns the parsed config dict. Raises FileNotFoundError if absent.
        """
        config_path = os.path.join(checkpoint_dir, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Model config not found: {config_path}")
        return RuntimeConfigBuilder.load_json(config_path)
