"""Runtime config builder for Flux.2."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys
from tiiny_export.exporters.image_gen.flux.specs import (
    MODELS,
    FluxConfig,
    parse_size,
)


class FluxConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self._cfg: FluxConfig = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        import os

        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        text_encoder_hmm = artifact_registry.get_hmm("text_encoder", "__default__")
        if not text_encoder_hmm:
            raise RuntimeError("Missing required HMM artifact for text_encoder[__default__]")
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        dyn_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))
        vae_decoder_hmm = artifact_registry.get_hmm_map("vae")
        vae_encoder_hmm = artifact_registry.get_hmm_map("vae_encoder")

        transformer_buckets = []
        if dyn_keys is not None:
            for capacity in sorted(int(k) for k in dyn_keys):
                transformer_buckets.append(
                    {
                        "tokens": capacity,
                        "total_tokens": self._cfg.context_length + capacity,
                        "hmm_path": self._config_path(transformer_hmm[capacity]),
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                        "active_image_tokens_input": "active_image_tokens",
                        "token_order": ["text", "image"],
                    }
                )
            max_transformer_tokens = max(int(k) for k in dyn_keys)
        else:
            missing = [capacity for capacity in self._cfg.transformer_token_buckets if capacity not in transformer_hmm]
            if missing:
                raise RuntimeError(f"Missing FLUX transformer HMM buckets: {missing}")
            for capacity in self._cfg.transformer_token_buckets:
                transformer_buckets.append(
                    {
                        "tokens": capacity,
                        "hmm_path": self._config_path(transformer_hmm[capacity]),
                    }
                )
            max_transformer_tokens = max(self._cfg.transformer_token_buckets)

        vae_decoder_tiles = []
        for vae_tile_size in self._cfg.vae_decoder_tile_sizes:
            width, height = parse_size(vae_tile_size)
            vae_decoder_tiles.append(
                {
                    "width": width,
                    "height": height,
                    "packed_latent_overlap": self._cfg.vae_decoder_tile_overlaps[vae_tile_size],
                    "hmm_path": self._config_path(vae_decoder_hmm[vae_tile_size]),
                }
            )

        vae_encoder_tiles = []
        for vae_tile_size in self._cfg.vae_encoder_tile_sizes:
            width, height = parse_size(vae_tile_size)
            vae_encoder_tiles.append(
                {
                    "width": width,
                    "height": height,
                    "packed_latent_overlap": self._cfg.vae_encoder_tile_overlaps[vae_tile_size],
                    "hmm_path": self._config_path(vae_encoder_hmm[vae_tile_size]),
                }
            )

        config_json = {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": self._cfg.default_steps,
            "default_guidance_scale": self._cfg.default_guidance_scale,
            "weight_manifests": {
                component: self._config_path(path)
                for component, path in artifact_registry.get_weight_manifests(
                    ("text_encoder", "transformer", "vae", "vae_encoder")
                ).items()
            },
            "tokenizer_dir": "tokenizer",
            "vae_scale_factor": 8,
            "token_embedding_path": "token_embedding.safetensors",
            "max_text_tokens": self._cfg.context_length,
            "text_cache_capacity": self._cfg.context_length,
            "embedding_length": self._cfg.embedding_length,
            "text_in_dim": self._cfg.text_in_dim,
            "text_encoder_hmm_path": self._config_path(text_encoder_hmm),
            "transformer_buckets": transformer_buckets,
            "transformer_input_layout": "target_reference_packed",
            "vae_decoder_tiling": {
                "tiles": vae_decoder_tiles,
            },
            "vae_encoder_tiling": {
                "tiles": vae_encoder_tiles,
            },
            "recommended_resolutions": [],
            "constraints": {
                "multiple_of": 16,
                "max_transformer_tokens": max_transformer_tokens,
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
        }
        for image_size in self._cfg.image_sizes:
            width, height = parse_size(image_size)
            config_json["recommended_resolutions"].append(
                {
                    "width": width,
                    "height": height,
                }
            )
        return config_json
