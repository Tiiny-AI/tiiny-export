"""Runtime config builder for ERNIE Image."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    relpath_or_same,
    required_hmm,
)
from tiiny_export.exporters.image_gen.ernie_image.specs import (
    MODELS,
    ErnieImageConfig,
    parse_size,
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
        return relpath_or_same(path, self._output_dir)

    def _load_runtime_metadata(self) -> dict[str, Any]:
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

        text_encoder_hmm = required_hmm(artifact_registry, "text_encoder", "__default__", self._output_dir)
        transformer_hmm = artifact_registry.get_hmm_map("transformer")
        vae_hmm = artifact_registry.get_hmm_map("vae")
        pe_hmm = artifact_registry.get_hmm_map("pe")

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
                    "token_order": ["text", "image"],
                }
            )
        transformer_config["dynamic_tokens"] = True
        transformer_config["token_order"] = ["text", "image"]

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
            "transformer_buckets": transformer_buckets,
            "recommended_resolutions": [
                {"width": parse_size(size)[0], "height": parse_size(size)[1]} for size in self._cfg.image_sizes
            ],
            "constraints": {
                "multiple_of": vae_scale_factor,
                "max_transformer_tokens": max_transformer_tokens,
                "max_width": max(parse_size(size)[0] for size in self._cfg.image_sizes),
                "max_height": max(parse_size(size)[1] for size in self._cfg.image_sizes),
            },
            "max_text_tokens": self._cfg.context_length,
            "token_embedding_path": self._cfg.embeddings["token_embedding.safetensors"],
            "text_encoder_hmm_path": text_encoder_hmm,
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

        return config_json
