"""Runtime config builder for Qwen-Image 2.1.

Everything here is read back off the ``ArtifactRegistry`` rather than inferred: the bucket lists, the HMM
paths and the capacities are whatever actually compiled, and a missing bucket is a hard error instead of an
entry the runtime would silently fall back from. The component filenames follow ``package``'s layout, so a
``package`` rerun from an existing ``artifacts.json`` produces the same config.
"""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    dynamic_component_keys,
    relpath_or_same,
    required_hmm,
)
from tiiny_export.exporters.image_gen.qwenimage21.specs import (
    DIT_PREFIX_CAPACITY,
    MODELS,
    QwenImage21Config,
    parse_size,
)


VISION_NUM_GRID_PER_SIDE = 48
VAE_SCALE_FACTOR = 16
LATENT_CHANNELS = 64
ROPE_AXES_DIM = [16, 56, 56]
ROPE_THETA = 10000.0
DEEPSTACK_TAPS = 3


class QwenImage21ConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self._cfg: QwenImage21Config = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        return relpath_or_same(path, self._output_dir)

    def _required_hmm(self, registry: ArtifactRegistry, component: str, key):
        return required_hmm(registry, component, key, self._output_dir)

    def _required_hmm_map(self, registry: ArtifactRegistry, component: str) -> dict:
        hmm_map = registry.get_hmm_map(component)
        if not hmm_map:
            raise RuntimeError(f"Component {component!r} exported no HMM artifacts")
        return hmm_map

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        cfg = self._cfg
        text_hmm = self._required_hmm(artifact_registry, "text_encoder", "__default__")
        vision_hmms = self._required_hmm_map(artifact_registry, "vision")
        decoder_hmm = self._required_hmm(artifact_registry, "vae_decoder", "__default__")
        encoder_hmm = self._required_hmm(artifact_registry, "vae_encoder", "__default__")
        vision_buckets = []
        for grid_h, grid_w in cfg.vision_grids:
            key = f"{grid_w}x{grid_h}"
            if key not in vision_hmms:
                raise RuntimeError(f"Missing vision HMM bucket {key}")
            patches = grid_h * grid_w
            vision_buckets.append(
                {
                    "hmm_path": self._config_path(vision_hmms[key]),
                    "max_patch_tokens": patches,
                }
            )

        text_prefill = self._required_hmm(artifact_registry, "transformer_prefix_text", cfg.input_sequence_length)
        image_prefix_tokens = max(grid_h * grid_w for grid_h, grid_w in cfg.vision_grids)
        image_prefill_buckets = [
            {
                "tokens": image_prefix_tokens,
                "hmm_path": self._required_hmm(artifact_registry, "transformer_prefix_image", image_prefix_tokens),
            }
        ]
        dyn_targets = dynamic_component_keys(
            artifact_registry, "transformer_target_image", Path(self._output_dir or ".")
        )
        if dyn_targets is not None:
            target_buckets = [
                {
                    "tokens": int(capacity),
                    "hmm_path": self._required_hmm(artifact_registry, "transformer_target_image", capacity),
                    "dynamic_tokens": True,
                    "active_tokens_input": "active_tokens",
                    "window_tokens": 512,
                }
                for capacity in sorted(int(k) for k in dyn_targets)
            ]
        else:
            target_buckets = [
                {
                    "width": parse_size(size)[0],
                    "height": parse_size(size)[1],
                    "tokens": capacity,
                    "hmm_path": self._required_hmm(artifact_registry, "transformer_target_image", capacity),
                }
                for size, capacity in cfg.target_profiles
            ]

        config_json = {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": cfg.default_steps,
            "default_guidance_scale": self._cfg.default_guidance_scale,
            "weight_manifests": {
                component: self._config_path(path)
                for component, path in artifact_registry.get_weight_manifests(
                    (
                        "text_encoder",
                        "vision",
                        "vae_decoder",
                        "vae_encoder",
                        "transformer_prefix_text",
                        "transformer_prefix_image",
                        "transformer_target_image",
                    )
                ).items()
            },
            "supported_modes": ["text_to_image", "image_to_image", "multi_image_reference"],
            "recommended_resolutions": [
                {"width": parse_size(size)[0], "height": parse_size(size)[1]} for size in cfg.image_sizes
            ],
            # The exporter copies `model_dir/processor` verbatim, so the runtime loads the Qwen3-VL processor
            # (tokenizer included) from here.
            "tokenizer_dir": "processor",
            "token_embedding_path": cfg.embeddings["token_embedding.safetensors"],
            "text_encoder_hmm_path": text_hmm,
            "text_cache_capacity": 8192,
            "text_prefill_length": cfg.input_sequence_length,
            "text_hidden_size": 4096,
            "deepstack_taps": DEEPSTACK_TAPS,
            "vision_buckets": vision_buckets,
            "vision": {"num_grid_per_side": VISION_NUM_GRID_PER_SIDE},
            "rope_axes_dim": ROPE_AXES_DIM,
            "rope_theta": ROPE_THETA,
            "dit_joint_layout": "prefix_kv_target",
            "transformer_cache": {
                "prefix_capacity": DIT_PREFIX_CAPACITY,
                "cache_capacity": DIT_PREFIX_CAPACITY,
                "text_prefill_hmm_path": text_prefill,
                "image_prefill_buckets": image_prefill_buckets,
                "target_buckets": target_buckets,
                "max_condition_images": 10,
                "max_condition_pixels": 4 * 1024 * 1024,
            },
            "vae_scale_factor": VAE_SCALE_FACTOR,
            "latent_channels": LATENT_CHANNELS,
            "vae_decoder_hmm_path": decoder_hmm,
            "vae_encoder_hmm_path": encoder_hmm,
            "vae_tile_size": cfg.vae_tile_size,
        }

        return config_json

