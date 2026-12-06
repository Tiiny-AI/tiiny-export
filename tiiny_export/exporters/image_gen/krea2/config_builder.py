from __future__ import annotations

import os
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys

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
        if self.output_dir and os.path.isabs(path):
            return os.path.relpath(path, self.output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        text = artifact_registry.get_hmm("text_encoder", "__default__")
        transformers = artifact_registry.get_hmm_map("transformer")
        vaes = artifact_registry.get_hmm_map("vae")
        tiles = []
        for size in self.cfg.vae_tile_sizes:
            w, h = parse_size(size)
            tiles.append(
                {
                    "hmm_path": self._path(vaes[size]),
                    "width": w,
                    "height": h,
                    "latent_overlap": self.cfg.vae_tile_overlaps[size],
                }
            )
        config = {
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
            "token_embedding_path": "token_embedding.safetensors",
            "max_text_tokens": self.cfg.context_length,
            "text_prefill_length": self.cfg.context_length,
            "embedding_length": 2560,
            "prompt_hidden_layers": len(self.cfg.text_encoder_select_layers),
            "prompt_hidden_size": 2560,
            "text_encoder_hmm_path": self._path(text),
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
            "transformer_buckets": [],
            "recommended_resolutions": [],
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
        }
        dynamic_key = dynamic_bucket_key(self.cfg)
        dynamic_capacity = dynamic_image_capacity(self.cfg)
        dynamic_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self.output_dir or "."))
        is_dynamic = dynamic_key in transformers or (dynamic_keys is not None and dynamic_key in dynamic_keys)
        if is_dynamic:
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
            config["transformer_buckets"].append(bucket_entry)
            config["dynamic_transformer"] = {
                "enabled": True,
                "active_tokens_input": "active_tokens",
                "active_image_tokens_input": "active_image_tokens",
                "token_order": ["text", "image"],
                "max_image_tokens": dynamic_capacity,
                "max_total_tokens": self.cfg.context_length + dynamic_capacity,
                "window_tokens": 512,
            }
        else:
            for size in self.cfg.transformer_input_sizes:
                w, h = parse_size(size)
                config["transformer_buckets"].append(
                    {
                        "hmm_path": self._path(transformers[size]),
                        "width": w,
                        "height": h,
                        "tokens": transformer_token_count(size),
                    }
                )
        for size in self.cfg.image_sizes:
            w, h = parse_size(size)
            config["recommended_resolutions"].append({"width": w, "height": h})
        return config
