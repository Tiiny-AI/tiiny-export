"""Runtime config builder for Stable Diffusion 3.5 Large."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, dynamic_component_keys
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.specs import (
    MODELS,
    SD35Config,
    parse_size,
    transformer_token_count,
)


class SD35ConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self._cfg: SD35Config = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        clip_l_hmm = artifact_registry.get_hmm("clip_l", "__default__")
        clip_g_hmm = artifact_registry.get_hmm("clip_g", "__default__")
        t5_hmm = artifact_registry.get_hmm("t5", "__default__")
        missing = [
            component
            for component, path in (("clip_l", clip_l_hmm), ("clip_g", clip_g_hmm), ("t5", t5_hmm))
            if not path
        ]
        if missing:
            raise RuntimeError(f"Missing required HMM artifact(s): {', '.join(missing)}")
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        vae_hmm = artifact_registry.get_hmm_map("vae")
        dyn_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))

        transformer_buckets = []
        if dyn_keys is not None:
            text_len = self._cfg.clip_sequence_length + self._cfg.t5_sequence_length
            padded_text_len = ceil_multiple(text_len, 256)
            for key in dyn_keys:
                cap = int(str(key).removeprefix("dynamic_"))
                transformer_buckets.append(
                    {
                        "tokens": cap,
                        "text_sequence_length": text_len,
                        "padded_text_sequence_length": padded_text_len,
                        "total_tokens": padded_text_len + cap,
                        "hmm_path": self._config_path(transformer_hmm[key]),
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                        "active_image_tokens_input": "active_image_tokens",
                        "token_order": ["text", "image"],
                    }
                )
            max_transformer_tokens = max(int(str(key).removeprefix("dynamic_")) for key in dyn_keys)
        else:
            for image_size in self._cfg.transformer_input_sizes:
                width, height = parse_size(image_size)
                transformer_buckets.append(
                    {
                        "width": width,
                        "height": height,
                        "tokens": transformer_token_count(image_size),
                        "hmm_path": self._config_path(transformer_hmm[image_size]),
                    }
                )
            max_transformer_tokens = max(transformer_token_count(size) for size in self._cfg.transformer_input_sizes)

        vae_tiles = []
        for tile_size in self._cfg.vae_tile_sizes:
            width, height = parse_size(tile_size)
            vae_tiles.append(
                {
                    "width": width,
                    "height": height,
                    "latent_overlap": self._cfg.vae_tile_overlaps[tile_size],
                    "hmm_path": self._config_path(vae_hmm[tile_size]),
                }
            )

        return {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": self._cfg.default_steps,
            "default_guidance_scale": self._cfg.default_guidance_scale,
            "weight_manifests": {
                component: self._config_path(path)
                for component, path in artifact_registry.get_weight_manifests(
                    ("clip_l", "clip_g", "t5", "transformer", "vae")
                ).items()
            },
            "tokenizers": {
                "clip_l": "tokenizer",
                "clip_g": "tokenizer_2",
                "t5": "tokenizer_3",
            },
            "text_encoders": {
                "clip_l": {
                    "hmm_path": self._config_path(clip_l_hmm),
                    "token_embedding_path": "clip_l_token_embedding.safetensors",
                    "sequence_length": self._cfg.clip_sequence_length,
                    "hidden_size": self._cfg.clip_l_hidden_size,
                    "projection_dim": self._cfg.clip_l_projection_dim,
                },
                "clip_g": {
                    "hmm_path": self._config_path(clip_g_hmm),
                    "token_embedding_path": "clip_g_token_embedding.safetensors",
                    "sequence_length": self._cfg.clip_sequence_length,
                    "hidden_size": self._cfg.clip_g_hidden_size,
                    "projection_dim": self._cfg.clip_g_projection_dim,
                },
                "t5": {
                    "hmm_path": self._config_path(t5_hmm),
                    "token_embedding_path": "t5_token_embedding.safetensors",
                    "sequence_length": self._cfg.t5_sequence_length,
                    "hidden_size": self._cfg.t5_hidden_size,
                },
            },
            "conditioning": {
                "joint_attention_dim": self._cfg.transformer_joint_attention_dim,
                "pooled_projection_dim": self._cfg.transformer_pooled_projection_dim,
            },
            "transformer": {
                "in_channels": self._cfg.transformer_in_channels,
                "out_channels": self._cfg.transformer_out_channels,
                "patch_size": self._cfg.transformer_patch_size,
                "caption_projection_dim": self._cfg.transformer_caption_projection_dim,
                "position_embedding_path": "transformer_position_embedding.safetensors",
                "position_embedding_max_size": self._cfg.transformer_position_embedding_max_size,
            },
            "timestep_embedding": {"embedding_dim": 256, "cosine_first": True, "frequency_shift": 0},
            "transformer_buckets": transformer_buckets,
            "vae": {
                "scale_factor": self._cfg.vae_scale_factor,
                "scaling_factor": self._cfg.vae_scaling_factor,
                "shift_factor": self._cfg.vae_shift_factor,
            },
            "vae_decoder_tiling": {"tiles": vae_tiles},
            "recommended_resolutions": [
                {"width": parse_size(size)[0], "height": parse_size(size)[1]} for size in self._cfg.image_sizes
            ],
            "constraints": {
                "multiple_of": 16,
                "max_transformer_tokens": max_transformer_tokens,
            },
        }
