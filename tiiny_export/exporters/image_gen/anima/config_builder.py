"""Runtime config builder for Anima."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys
from tiiny_export.exporters.image_gen.anima.specs import (
    LOCAL_QWEN_TOKENIZER_DIR,
    LOCAL_T5_TOKENIZER_DIR,
    MODELS,
    AnimaConfig,
    max_position_size_for_bucket,
    parse_size,
    transformer_token_count,
    vae_overlap_for,
)


class AnimaConfigBuilder:
    def __init__(
        self,
        model_type: str,
        *,
        output_dir: str | None = None,
    ) -> None:
        self._cfg: AnimaConfig = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        vae_scale_factor = self._cfg.vae_scale_factor
        patch_size = self._cfg.patch_size

        text_encoder_hmm = artifact_registry.get_hmm("text_encoder", "__default__")
        if not text_encoder_hmm:
            raise RuntimeError("Missing required HMM artifact for text_encoder[__default__]")
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        vae_hmm = artifact_registry.get_hmm_map("vae")

        vae_tiles = []
        for vae_tile_size in self._cfg.vae_tile_sizes:
            vae_tile_width, vae_tile_height = parse_size(vae_tile_size)
            vae_tiles.append(
                {
                    "hmm_path": self._config_path(vae_hmm[vae_tile_size]),
                    "width": vae_tile_width,
                    "height": vae_tile_height,
                    "latent_overlap": vae_overlap_for(self._cfg, vae_tile_size),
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
                    ("text_encoder", "transformer", "vae")
                ).items()
            },
            "tokenizer_qwen_dir": LOCAL_QWEN_TOKENIZER_DIR,
            "tokenizer_t5_dir": LOCAL_T5_TOKENIZER_DIR,
            "token_embedding_path": "qwen_token_embedding.safetensors",
            "t5xxl_token_embedding_path": "t5xxl_token_embedding.safetensors",
            "max_text_tokens": self._cfg.context_length,
            "text_cache_capacity": self._cfg.context_length,
            "text_prefill_length": self._cfg.input_sequence_length,
            "qwen_embedding_size": 1024,
            "t5_embedding_size": 1024,
            "condition_hidden_size": 1024,
            "text_encoder_hmm_path": self._config_path(text_encoder_hmm),
            "vae_scale_factor": vae_scale_factor,
            "vae_decoder_tiling": {
                "tiles": vae_tiles,
            },
            "transformer_buckets": [],
            "recommended_resolutions": [],
            "constraints": {
                "multiple_of": vae_scale_factor * patch_size,
                "max_transformer_tokens": max(
                    transformer_token_count(size) for size in self._cfg.transformer_input_sizes
                ),
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
            "patch_size": patch_size,
            "latent_channels": self._cfg.latent_channels,
            "t5_max_text_tokens": self._cfg.context_length,
            "timestep_embedding": {
                "embedding_dim": 2048,
                "cosine_first": True,
                "frequency_shift": 0.0,
                "scale": 1.0,
                "max_period": 10000,
            },
        }
        dyn_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))
        if dyn_keys is not None:
            max_pos_w = max(parse_size(s)[0] for s in self._cfg.image_sizes)
            max_pos_h = max(parse_size(s)[1] for s in self._cfg.image_sizes)
            for key in dyn_keys:
                cap = int(str(key).removeprefix("dynamic_"))
                config_json["transformer_buckets"].append(
                    {
                        "hmm_path": self._config_path(transformer_hmm[key]),
                        "tokens": cap,
                        "max_position_width": max_pos_w,
                        "max_position_height": max_pos_h,
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                    }
                )
            config_json["constraints"]["max_transformer_tokens"] = max(
                int(str(key).removeprefix("dynamic_")) for key in dyn_keys
            )
        else:
            for transformer_size in self._cfg.transformer_input_sizes:
                transformer_width, transformer_height = parse_size(transformer_size)
                max_position_width, max_position_height = max_position_size_for_bucket(self._cfg, transformer_size)
                config_json["transformer_buckets"].append(
                    {
                        "hmm_path": self._config_path(transformer_hmm[transformer_size]),
                        "width": transformer_width,
                        "height": transformer_height,
                        "tokens": transformer_token_count(transformer_size),
                        "max_position_width": max_position_width,
                        "max_position_height": max_position_height,
                    }
                )
        for image_size in self._cfg.image_sizes:
            width, height = parse_size(image_size)
            config_json["recommended_resolutions"].append(
                {
                    "width": width,
                    "height": height,
                }
            )

        return config_json
