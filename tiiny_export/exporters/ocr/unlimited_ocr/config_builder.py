"""Runtime config builder for Unlimited OCR."""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import ROPE_PARAMETERS_ASSET, VISION_TOKEN_ASSET, UnlimitedOCRConfig


class UnlimitedOCRConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_type: str,
        cfg: UnlimitedOCRConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self._model_name = model_name
        self._model_type = model_type
        self._cfg = cfg
        self._output_dir = output_dir
        self._create_time = create_time

    def _relpath(self, path: str) -> str:
        return os.path.relpath(path, self._output_dir) if os.path.isabs(path) else path

    def _hmm_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_hmm(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
        return self._relpath(path)

    def _port_path(self, registry: ArtifactRegistry, component: str, key: object) -> str:
        path = registry.get_craft_port(component, key)
        if not path:
            raise RuntimeError(f"Missing Craft {component}[{key}] port metadata")
        return self._relpath(path)

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        if len(self._cfg.input_sequence_lengths) != 2:
            raise RuntimeError(
                "Unlimited OCR config requires exactly two sequence lengths (prefill/decode), "
                f"got {self._cfg.input_sequence_lengths!r}"
            )

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        packages = artifact_registry.get_weight_packages()
        for component in ("sam_encoder", "clip_projector", "text_encoder"):
            if component not in packages or artifact_registry.get_craft_component(component) is None:
                raise RuntimeError(f"Missing materialized Craft {component} component")

        image_sizes = (
            [self._cfg.global_image_size]
            if self._cfg.global_image_size == self._cfg.local_image_size
            else [self._cfg.global_image_size, self._cfg.local_image_size]
        )
        vision_profiles = [
            {
                "image_size": size,
                "sam_hmm_path": self._hmm_path(artifact_registry, "sam_encoder", str(size)),
                "sam_ports_path": self._port_path(artifact_registry, "sam_encoder", str(size)),
                "clip_hmm_path": self._hmm_path(artifact_registry, "clip_projector", str(size)),
                "clip_ports_path": self._port_path(artifact_registry, "clip_projector", str(size)),
            }
            for size in image_sizes
        ]

        return {
            "model_name": self._model_name,
            "model_type": self._model_type,
            "create_time": self._create_time,
            "tokenizer_dir": self._model_name,
            "context_length": self._cfg.context_length,
            "prefill_length": prefill_seq_len,
            "num_layers": self._cfg.llm_layers,
            "hidden_size": self._cfg.hidden_size,
            "num_attention_heads": self._cfg.num_attention_heads,
            "num_key_value_heads": self._cfg.num_key_value_heads,
            "head_dim": self._cfg.head_dim,
            "text_abi_version": 2,
            "rope": {
                "policy": "runtime_cos_sin",
                "parameters_path": ROPE_PARAMETERS_ASSET,
                "cos_input": "rope_cos",
                "sin_input": "rope_sin",
                "layout": "half_rotate",
                "dtype": "float16",
                "rotary_dim": self._cfg.head_dim,
                "cache_offset_input": "valid_length",
            },
            "vocab_size": self._cfg.vocab_size,
            "input_sequence_lengths": list(self._cfg.input_sequence_lengths),
            "prefill_path": self._hmm_path(artifact_registry, "text_encoder", prefill_seq_len),
            "decode_path": self._hmm_path(artifact_registry, "text_encoder", decode_seq_len),
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "sliding_window": self._cfg.sliding_window,
            "cache_policy": "masked_sliding_window",
            "mask_policy": "runtime_additive_sliding_window_mask",
            "attention_mask_dtype": "float16",
            "attention_mask_visible_value": 0,
            "attention_mask_masked_value": "fp16_min_or_large_negative",
            # The text graph always gathers the last token before the LM head.
            "keep_all_logits": False,
            "backend": "craft",
            "weight_package_path": self._relpath(packages["text_encoder"]["index"]),
            "weight_packages": {
                comp: self._relpath(packages[comp]["index"])
                for comp in ("sam_encoder", "clip_projector", "text_encoder")
            },
            "prefill_ports_path": self._port_path(artifact_registry, "text_encoder", prefill_seq_len),
            "decode_ports_path": self._port_path(artifact_registry, "text_encoder", decode_seq_len),
            "vision": {
                "enabled": True,
                "backend": "craft",
                "supported_modes": ["text", "crop", "base"],
                "image_sizes": image_sizes,
                "profiles": vision_profiles,
                "sam_weight_package_path": self._relpath(packages["sam_encoder"]["index"]),
                "clip_weight_package_path": self._relpath(packages["clip_projector"]["index"]),
                "vision_asset_path": VISION_TOKEN_ASSET,
            },
        }
