"""Runtime config builder for Z-Image Turbo."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys
from tiiny_export.exporters.image_gen.z_image_turbo.specs import (
    MODELS,
    ZImageTurboConfig,
    parse_size,
    transformer_token_count,
)


class ZImageTurboConfigBuilder:
    def __init__(
        self, model_type: str, *, output_dir: str | None = None, config: ZImageTurboConfig | None = None
    ) -> None:
        self._cfg: ZImageTurboConfig = config if config is not None else MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        import os

        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        vae_scale_factor = 8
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
                    "latent_overlap": self._cfg.vae_tile_overlaps[vae_tile_size],
                }
            )

        packages = artifact_registry.get_weight_packages()
        if packages and set(packages) != {"text_encoder", "transformer", "vae"}:
            raise RuntimeError("Z-Image external weights require all three component packages")
        config_json = {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": self._cfg.default_steps,
            "default_guidance_scale": self._cfg.default_guidance_scale,
            "weight_manifests": {
                component: self._config_path(package["index"]) for component, package in packages.items()
            },
            "tokenizer_dir": "tokenizer",
            "vae_scale_factor": vae_scale_factor,
            "vae_decoder_tiling": {
                "tiles": vae_tiles,
            },
            "transformer_buckets": [],
            "recommended_resolutions": [],
            "constraints": {
                "multiple_of": vae_scale_factor * 2,
                "max_transformer_tokens": max(
                    transformer_token_count(size) for size in self._cfg.transformer_input_sizes
                ),
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
            "token_embedding_path": "token_embedding.safetensors",
            "max_text_tokens": self._cfg.context_length,
            "text_prefill_length": self._cfg.context_length,
            "embedding_length": 2560,
            "text_encoder_hmm_path": self._config_path(text_encoder_hmm),
        }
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
                        "token_order": ["caption", "image"],
                    }
                )
            config_json["constraints"]["max_transformer_tokens"] = max(
                int(str(key).removeprefix("dynamic_")) for key in dynamic_keys
            )
        else:
            for transformer_size in self._cfg.transformer_input_sizes:
                transformer_width, transformer_height = parse_size(transformer_size)
                config_json["transformer_buckets"].append(
                    {
                        "hmm_path": self._config_path(transformer_hmm[transformer_size]),
                        "width": transformer_width,
                        "height": transformer_height,
                        "tokens": transformer_token_count(transformer_size),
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
