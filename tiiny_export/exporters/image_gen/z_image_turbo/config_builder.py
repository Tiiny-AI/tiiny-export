"""Runtime config builder for Z-Image Turbo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    relpath_or_same,
    required_hmm,
)
from tiiny_export.exporters.image_gen.z_image_turbo.specs import (
    MODELS,
    ZImageTurboConfig,
    parse_size,
)


class ZImageTurboConfigBuilder:
    def __init__(
        self, model_type: str, *, output_dir: str | None = None, config: ZImageTurboConfig | None = None
    ) -> None:
        self._cfg: ZImageTurboConfig = config if config is not None else MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        return relpath_or_same(path, self._output_dir)

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict[str, Any]:
        vae_scale_factor = 8
        text_encoder_hmm = required_hmm(artifact_registry, "text_encoder", "__default__", self._output_dir)
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        vae_hmm = artifact_registry.get_hmm_map("vae")

        vae_tiles = []
        for vae_tile_size in self._cfg.vae_tile_sizes:
            if vae_tile_size not in vae_hmm:
                raise RuntimeError(f"Missing required HMM artifact for vae[{vae_tile_size}]")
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

        dynamic_keys = dynamic_component_keys(artifact_registry, "transformer", Path(self._output_dir or "."))
        if dynamic_keys is None:
            raise RuntimeError("Component 'transformer' must expose dynamic 'active_tokens' port")

        transformer_buckets = []
        max_transformer_tokens = 0
        for key in dynamic_keys:
            cap = int(str(key).removeprefix("dynamic_"))
            max_transformer_tokens = max(max_transformer_tokens, cap)
            transformer_buckets.append(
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

        return {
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
            "transformer_buckets": transformer_buckets,
            "recommended_resolutions": [
                {"width": parse_size(image_size)[0], "height": parse_size(image_size)[1]}
                for image_size in self._cfg.image_sizes
            ],
            "constraints": {
                "multiple_of": vae_scale_factor * 2,
                "max_transformer_tokens": max_transformer_tokens,
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "max_text_tokens": self._cfg.context_length,
            "text_prefill_length": self._cfg.context_length,
            "embedding_length": 2560,
            "text_encoder_hmm_path": text_encoder_hmm,
        }
