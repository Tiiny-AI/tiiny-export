"""Runtime configuration builder for MiniCPM-V 4.5."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import apply_dynamic_vision_config

from .specs import MiniCPMV4_5Config


class MiniCPMV4_5ConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        cfg: MiniCPMV4_5Config,
        output_dir: str,
        create_time: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cfg = cfg
        self._output_dir = output_dir
        self._create_time = create_time

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "MiniCPM-V 4.5 config requires exactly two sequence lengths "
                f"(prefill/decode), got {self._cfg.input_sequence_lengths!r}"
            )

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        max_h, max_w = self._cfg.resampler_max_size

        llm_prefill = self._hmm_path(artifact_registry, "llm", prefill_seq_len)
        llm_decode = self._hmm_path(artifact_registry, "llm", decode_seq_len)
        config: dict[str, Any] = {
            "model_name": self._model_name,
            "embedding_len": self._cfg.llm_hidden_size,
            "image_token_id": 151655,
            "vision_start_token_id": 151652,
            "vision_end_token_id": 151653,
            "vision_pad_token_id": 151654,
            "video_pad_token_id": 151656,
            "image_token_num": self._cfg.image_token_num,
            "query_num": self._cfg.query_num,
            "vision_patch_size": self._cfg.vision_patch_size,
            "vision_image_size": self._cfg.vision_image_size,
            "resampler_max_size": [max_h, max_w],
            "context_length": self._cfg.context_length,
            "num_llm_layers": self._cfg.llm_layers,
            "hf_model_path": self._model_name,
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "hmm_text_prefill_llm_path": llm_prefill,
            "hmm_text_decode_llm_path": llm_decode,
            "hmm_vision_prefill_llm_path": llm_prefill,
            "hmm_vision_decode_llm_path": llm_decode,
            "supports_multi_image": True,
            "flex_vision_attention_mask": True,
            "models": [],
        }
        if self._create_time is not None:
            config["create_time"] = self._create_time
        weight_manifests = {
            component: os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
            for component, path in artifact_registry.get_weight_manifests(("llm", "vision_encoder")).items()
        }
        if "llm" not in weight_manifests or artifact_registry.get_craft_component("llm") is None:
            raise RuntimeError("Missing materialized Craft llm component")
        config["weight_manifests"] = weight_manifests
        config["backend"] = "craft"
        for mode, length in (("prefill", prefill_seq_len), ("decode", decode_seq_len)):
            path = artifact_registry.get_craft_port("llm", length)
            if not path:
                raise RuntimeError(f"Missing Craft llm[{length}] port metadata")
            config[f"{mode}_ports_path"] = os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path
        apply_dynamic_vision_config(
            config,
            artifact_registry=artifact_registry,
            output_dir=self._output_dir,
            family="siglip_resampler",
            patch_capacity=1024,
            window=512,
            max_patch_tokens=max_h * max_w,
            max_image_tokens=self._cfg.image_token_num,
            extra_model={
                "query_num": self._cfg.query_num,
                "num_grid_per_side": self._cfg.vision_image_size // self._cfg.vision_patch_size,
            },
        )
        return config
