"""Runtime config builder for Krea 2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    relpath_or_same,
    required_hmm,
)

from .specs import (
    MODELS,
    dynamic_bucket_key,
    dynamic_image_capacity,
    max_latent_extent,
    parse_size,
    transformer_token_count,
)


class Krea2ConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self.cfg = MODELS[model_type]
        self._model_type = model_type
        self.output_dir = output_dir

    def _path(self, path: str) -> str:
        return relpath_or_same(path, self.output_dir)

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        text_hmm = required_hmm(artifact_registry, "text_encoder", "__default__", self.output_dir)
        transformers = artifact_registry.get_hmm_map("transformer")
        vaes = artifact_registry.get_hmm_map("vae")
        tiles = []
        for size in self.cfg.vae_tile_sizes:
            if size not in vaes:
                raise RuntimeError(f"Missing VAE HMM bucket {size!r}")
            w, h = parse_size(size)
            tiles.append(
                {
                    "hmm_path": self._path(vaes[size]),
                    "width": w,
                    "height": h,
                    "latent_overlap": self.cfg.vae_tile_overlaps[size],
                }
            )
        dynamic_key = dynamic_bucket_key(self.cfg)
        dynamic_capacity = dynamic_image_capacity(self.cfg)
        dynamic_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self.output_dir or "."))
        if dynamic_key not in transformers or dynamic_keys is None or dynamic_key not in dynamic_keys:
            raise RuntimeError(
                f"Component 'transformer' must export dynamic bucket {dynamic_key!r} with 'active_tokens' port"
            )

        bucket_entry: dict[str, object] = {
            "hmm_path": self._path(transformers[dynamic_key]),
            "tokens": dynamic_capacity,
            "total_tokens": self.cfg.context_length + dynamic_capacity,
            "max_image_tokens": dynamic_capacity,
            "max_total_tokens": self.cfg.context_length + dynamic_capacity,
            "dynamic_tokens": True,
            "active_tokens_input": "active_tokens",
            "active_image_tokens_input": "active_image_tokens",
            "token_order": ["text", "image"],
            "window_tokens": 512,
        }
        return {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": self.cfg.default_steps,
            "default_guidance_scale": self.cfg.default_guidance_scale + 1.0,
            "weight_manifests": {
                component: self._path(path)
                for component, path in artifact_registry.get_weight_manifests(
                    ("text_encoder", "transformer", "vae")
                ).items()
            },
            "tokenizer_dir": "tokenizer",
            "token_embedding_path": self.cfg.embeddings["token_embedding.safetensors"],
            "max_text_tokens": self.cfg.context_length,
            "text_prefill_length": self.cfg.context_length,
            "embedding_length": 2560,
            "prompt_hidden_layers": len(self.cfg.text_encoder_select_layers),
            "prompt_hidden_size": 2560,
            "text_encoder_hmm_path": text_hmm,
            "vae_scale_factor": 8,
            "patch_size": 2,
            "latent_channels": 16,
            "timestep_embedding": {
                "embedding_dim": 256,
                "scale": 1000.0,
                "max_period": 10000.0,
                "cosine_first": True,
            },
            "vae_decoder_tiling": {"tiles": tiles},
            "transformer_buckets": [bucket_entry],
            "recommended_resolutions": [
                {"width": parse_size(size)[0], "height": parse_size(size)[1]} for size in self.cfg.image_sizes
            ],
            "constraints": {
                "multiple_of": 16,
                "max_transformer_tokens": max(transformer_token_count(x) for x in self.cfg.transformer_input_sizes),
                "max_width": max(parse_size(x)[0] for x in self.cfg.image_sizes),
                "max_height": max(parse_size(x)[1] for x in self.cfg.image_sizes),
                # Per-axis latent capacity baked into every transformer bucket's rotary tables. A request
                # with more latent rows/columns than this would read outside them.
                "max_latent_height": max_latent_extent(self.cfg)[0],
                "max_latent_width": max_latent_extent(self.cfg)[1],
            },
            "dynamic_transformer": {
                "enabled": True,
                "active_tokens_input": "active_tokens",
                "active_image_tokens_input": "active_image_tokens",
                "token_order": ["text", "image"],
                "max_image_tokens": dynamic_capacity,
                "max_total_tokens": self.cfg.context_length + dynamic_capacity,
                "window_tokens": 512,
            },
        }
