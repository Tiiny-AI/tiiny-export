"""Runtime config builder for PP-OCRv6 recognition."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import PPOCRv6RecExporterConfig


class PPOCRv6ConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: PPOCRv6RecExporterConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir
        self._create_time = create_time

    def _relpath(self, path: str) -> str:
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def _hmm_path(self, registry: ArtifactRegistry, width: int) -> str:
        path = registry.get_hmm("text_recognition", width)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for text_recognition[{width}]")
        return self._relpath(path)

    def _port_path(self, registry: ArtifactRegistry, width: int) -> str:
        path = registry.get_craft_port("text_recognition", width)
        if not path:
            raise RuntimeError(f"Missing Craft text_recognition[{width}] port metadata")
        return self._relpath(path)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        models: list[dict[str, Any]] = []
        for width in self._cfg.widths:
            models.append(
                {
                    "image_width": width,
                    "image_height": self._cfg.height,
                    "hmm_rec_path": self._hmm_path(artifact_registry, width),
                    "rec_ports_path": self._port_path(artifact_registry, width),
                }
            )

        package = artifact_registry.get_weight_packages().get("text_recognition")
        if package is None or artifact_registry.get_craft_component("text_recognition") is None:
            raise RuntimeError("Missing materialized Craft text_recognition component")

        return {
            "model_name": self._model_name,
            "create_time": self._create_time,
            "task": "text_recognition",
            "hf_model_path": self._model_name,
            "image_height": self._cfg.height,
            "batch_size": self._cfg.batch_size,
            "input_name": "pixel_values",
            "output_name": "probs",
            "width_buckets": list(self._cfg.widths),
            "models": models,
            "backend": "craft",
            "weight_package_path": self._relpath(package["index"]),
            "weight_packages": {"text_recognition": self._relpath(package["index"])},
        }
