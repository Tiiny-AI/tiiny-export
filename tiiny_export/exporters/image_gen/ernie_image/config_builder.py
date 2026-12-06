"""Runtime config builder for ERNIE Image."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys
from tiiny_export.exporters.image_gen.ernie_image.specs import (
    MODELS,
    ErnieImageConfig,
)


class ErnieImageConfigBuilder:
    def __init__(
        self,
        model_type: str,
        *,
        output_dir: str | None = None,
    ) -> None:
        self._cfg: ErnieImageConfig = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def _load_runtime_metadata(self) -> dict:
        return {
            "vae_scale_factor": self._cfg.vae_scale_factor,
            "transformer": {
                "hidden_size": self._cfg.transformer_hidden_size,
                "in_channels": self._cfg.transformer_in_channels,
                "patch_size": self._cfg.transformer_patch_size,
                "text_in_dim": self._cfg.transformer_text_in_dim,
                "rope_theta": self._cfg.transformer_rope_theta,
                "rope_axes_dim": list(self._cfg.transformer_rope_axes_dim),
            },
            "pe": {
                "enabled": True,
                "pad_token_id": self._cfg.pe_pad_token_id,
                "max_new_tokens": self._cfg.pe_max_new_tokens,
                "temperature": 0.6,
                "top_p": 0.95,
            },
        }

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        metadata = self._load_runtime_metadata()
        vae_scale_factor = metadata["vae_scale_factor"]
        transformer_config = metadata["transformer"]

        text_encoder_hmm = artifact_registry.get_hmm("text_encoder", "__default__")
        if not text_encoder_hmm:
            raise RuntimeError("Missing required HMM artifact for text_encoder[__default__]")
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        vae_hmm = artifact_registry.get_hmm_map("vae")
        pe_hmm = artifact_registry.get_hmm_map("pe")

        vae_tiles = []
        for vae_tile_size in self._cfg.vae_tile_sizes:
            vae_tile_width, vae_tile_height = self._parse_size(vae_tile_size)
            vae_tiles.append(
                {
                    "hmm_path": self._config_path(vae_hmm[vae_tile_size]),
                    "width": vae_tile_width,
                    "height": vae_tile_height,
                    "latent_overlap": self._cfg.vae_tile_overlaps[vae_tile_size],
                }
            )

        config_json: dict[str, Any] = {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": self._cfg.default_steps,
            "default_guidance_scale": self._cfg.default_guidance_scale,
            "weight_manifests": {
                component: self._config_path(path)
                for component, path in artifact_registry.get_weight_manifests(
                    ("text_encoder", "transformer", "vae") + (("pe",) if pe_hmm else ())
                ).items()
            },
            "tokenizer_dir": "tokenizer",
            "vae_scale_factor": vae_scale_factor,
            "vae_decoder_tiling": {
                "tiles": vae_tiles,
            },
            "transformer_buckets": [],
            "recommended_resolutions": [],
            "constraints": {
                "multiple_of": vae_scale_factor,
                "max_transformer_tokens": max(
                    self._transformer_token_count(size) for size in self._cfg.transformer_input_sizes
                ),
                "max_width": max(self._parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(self._parse_size(size)[1] for size in self._cfg.image_sizes),
            },
            "max_text_tokens": self._cfg.context_length,
            "token_embedding_path": "token_embedding.safetensors",
            "text_encoder_hmm_path": self._config_path(text_encoder_hmm),
            "transformer": transformer_config,
            "text_cache_capacity": self._cfg.context_length,
            "text_prefill_length": self._cfg.input_sequence_length,
            "embedding_length": self._cfg.transformer_text_in_dim,
        }

        if pe_hmm:
            pe_prefill_seq_len = max(self._cfg.pe_input_sequence_lengths)
            pe_decode_seq_len = min(self._cfg.pe_input_sequence_lengths)
            config_json.update(
                {
                    "pe": metadata["pe"],
                    "pe_context_length": self._cfg.pe_context_length,
                    "pe_prefill_length": pe_prefill_seq_len,
                    "pe_input_sequence_lengths": self._cfg.pe_input_sequence_lengths,
                    "num_pe_layers": self._cfg.pe_layers,
                    "pe_tokenizer_dir": "pe_tokenizer",
                    "pe_token_embedding_path": "pe_token_embedding.safetensors",
                    "hmm_pe_prefill_path": self._config_path(pe_hmm[pe_prefill_seq_len]),
                    "hmm_pe_decode_path": self._config_path(pe_hmm[pe_decode_seq_len]),
                }
            )

        dynamic_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))
        if dynamic_keys is not None:
            for key in dynamic_keys:
                cap = int(str(key).removeprefix("dynamic_"))
                config_json["transformer_buckets"].append(
                    {
                        "hmm_path": self._config_path(transformer_hmm[key]),
                        "tokens": cap,
                        "total_tokens": self._cfg.context_length + cap,
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                        "active_image_tokens_input": "active_image_tokens",
                        "token_order": ["text", "image"],
                    }
                )
            config_json["constraints"]["max_transformer_tokens"] = max(
                int(str(key).removeprefix("dynamic_")) for key in dynamic_keys
            )
            config_json["transformer"]["dynamic_tokens"] = True
            config_json["transformer"]["token_order"] = ["text", "image"]
        else:
            for transformer_size in self._cfg.transformer_input_sizes:
                transformer_width, transformer_height = self._parse_size(transformer_size)
                config_json["transformer_buckets"].append(
                    {
                        "hmm_path": self._config_path(transformer_hmm[transformer_size]),
                        "width": transformer_width,
                        "height": transformer_height,
                        "tokens": self._transformer_token_count(transformer_size),
                    }
                )
        for image_size in self._cfg.image_sizes:
            width, height = self._parse_size(image_size)
            config_json["recommended_resolutions"].append(
                {
                    "width": width,
                    "height": height,
                }
            )

        return config_json

    @staticmethod
    def _parse_size(size: str) -> tuple[int, int]:
        width, height = size.split(":")
        return int(width), int(height)

    def _transformer_token_count(self, image_size: str) -> int:
        width, height = self._parse_size(image_size)
        token_stride = self._cfg.vae_scale_factor * self._cfg.transformer_patch_size
        if width % token_stride or height % token_stride:
            raise ValueError(f"Transformer image size {image_size} must be divisible by {token_stride}")
        return (width // token_stride) * (height // token_stride)
