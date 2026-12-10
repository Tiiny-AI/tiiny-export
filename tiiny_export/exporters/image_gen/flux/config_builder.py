"""Runtime config builder for Flux.2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    relpath_or_same,
    required_hmm,
)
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
        return relpath_or_same(path, self._output_dir)

    def _required_hmm(self, registry: ArtifactRegistry, component: str, key: Any) -> str:
        return required_hmm(registry, component, key, self._output_dir)

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        text_encoder_hmm = self._required_hmm(artifact_registry, "text_encoder", "__default__")
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        dyn_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))
        if dyn_keys is None:
            raise RuntimeError("Component 'transformer' must expose dynamic 'active_tokens' port")

        transformer_buckets = [
            {
                "tokens": capacity,
                "total_tokens": self._cfg.context_length + capacity,
                "hmm_path": self._config_path(transformer_hmm[capacity]),
                "dynamic_tokens": True,
                "active_tokens_input": "active_tokens",
                "active_image_tokens_input": "active_image_tokens",
                "token_order": ["text", "image"],
            }
            for capacity in sorted(int(k) for k in dyn_keys)
        ]
        max_transformer_tokens = max(int(k) for k in dyn_keys)

        vae_decoder_tiles = [
            {
                "width": parse_size(vae_tile_size)[0],
                "height": parse_size(vae_tile_size)[1],
                "packed_latent_overlap": self._cfg.vae_decoder_tile_overlaps[vae_tile_size],
                "hmm_path": self._required_hmm(artifact_registry, "vae", vae_tile_size),
            }
            for vae_tile_size in self._cfg.vae_decoder_tile_sizes
        ]

        vae_encoder_tiles = [
            {
                "width": parse_size(vae_tile_size)[0],
                "height": parse_size(vae_tile_size)[1],
                "packed_latent_overlap": self._cfg.vae_encoder_tile_overlaps[vae_tile_size],
                "hmm_path": self._required_hmm(artifact_registry, "vae_encoder", vae_tile_size),
            }
            for vae_tile_size in self._cfg.vae_encoder_tile_sizes
        ]

        return {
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
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "max_text_tokens": self._cfg.context_length,
            "text_cache_capacity": self._cfg.context_length,
            "embedding_length": self._cfg.embedding_length,
            "text_in_dim": self._cfg.text_in_dim,
            "text_encoder_hmm_path": text_encoder_hmm,
            "transformer_buckets": transformer_buckets,
            "transformer_input_layout": "target_reference_packed",
            "vae_decoder_tiling": {
                "tiles": vae_decoder_tiles,
            },
            "vae_encoder_tiling": {
                "tiles": vae_encoder_tiles,
            },
            "recommended_resolutions": [
                {"width": parse_size(image_size)[0], "height": parse_size(image_size)[1]}
                for image_size in self._cfg.image_sizes
            ],
            "constraints": {
                "multiple_of": 16,
                "max_transformer_tokens": max_transformer_tokens,
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
        }
