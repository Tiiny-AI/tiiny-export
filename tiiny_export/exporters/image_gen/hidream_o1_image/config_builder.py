"""Runtime configuration builder for HiDream-O1-Image Dev."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import ceil_multiple, dynamic_component_keys
from tiiny_export.exporters.image_gen.hidream_o1_image.specs import (
    MODELS,
    HiDreamO1Config,
    parse_size,
)


def _cached_capacities(prefix_length: int, pixel_capacity: int) -> tuple[int, int, int]:
    align = 512 if (prefix_length + 1 + pixel_capacity) >= 512 else 64
    padded_prefix = ceil_multiple(prefix_length, align)
    image_capacity = ceil_multiple(1 + pixel_capacity, align)
    cache_capacity = ceil_multiple(prefix_length + image_capacity, align)
    return padded_prefix, image_capacity, cache_capacity


class HiDreamO1ConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self._model_type = model_type
        self._cfg: HiDreamO1Config = MODELS[model_type]
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        import os

        if self._output_dir and path and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        root = Path(self._output_dir or ".")
        denoiser_hmms = artifact_registry.get_hmm_map("denoiser")
        vision_hmm = artifact_registry.get_hmm("vision", "__default__")
        if not vision_hmm:
            raise RuntimeError("Missing required HMM artifact for vision[__default__]")
        reference_denoiser_hmms = artifact_registry.get_hmm_map("reference_denoiser")
        text_prefill_hmm = artifact_registry.get_hmm("text_prefill", "__default__")
        reference_text_prefill_hmm = artifact_registry.get_hmm("reference_text_prefill", "__default__")

        cached_denoiser = dynamic_component_keys(
            artifact_registry, "denoiser", root, port_name="active_image_tokens"
        )
        cached_ref = dynamic_component_keys(
            artifact_registry, "reference_denoiser", root, port_name="active_image_tokens"
        )
        dyn_denoiser = dynamic_component_keys(artifact_registry, "denoiser", root)
        dyn_ref = dynamic_component_keys(artifact_registry, "reference_denoiser", root)
        if (cached_denoiser is None) != (cached_ref is None) or (dyn_denoiser is None) != (dyn_ref is None):
            raise RuntimeError("Mixed fixed/dynamic HiDream denoiser branches; re-export the denoiser group")

        extra_sections: dict = {}
        ref_by_target = dict(self._cfg.reference_image_token_buckets)

        if cached_denoiser is not None:
            if not text_prefill_hmm or not reference_text_prefill_hmm:
                raise RuntimeError("Cached dynamic HiDream denoiser requires text_prefill and reference_text_prefill")
            denoiser_buckets = []
            max_t2i_cache = 0
            padded_text = 0
            for capacity in sorted(cached_denoiser, key=int):
                padded_text, img_cap, cache_cap = _cached_capacities(self._cfg.text_sequence_length, int(capacity))
                max_t2i_cache = max(max_t2i_cache, cache_cap)
                denoiser_buckets.append(
                    {
                        "tokens": int(capacity),
                        "image_capacity": img_cap,
                        "total_tokens": cache_cap,
                        "dynamic_tokens": True,
                        "cached_text_prefix": True,
                        "kv_cache_layer_order": "ping_pong",
                        "active_tokens_input": "active_image_tokens",
                        "kv_store_length_input": "kv_store_length",
                        "total_active_tokens_input": "total_active_tokens",
                        "past_seq_length_input": "past_seq_length",
                        "hmm_path": self._config_path(denoiser_hmms[capacity]),
                    }
                )
            reference_denoiser_buckets = []
            max_ref_cache = 0
            padded_ref = 0
            for target_capacity in sorted(cached_ref, key=int):
                ref_cap = ref_by_target.get(int(target_capacity), int(target_capacity))
                padded_ref, img_cap, cache_cap = _cached_capacities(
                    self._cfg.reference_prefix_capacity, int(target_capacity) + ref_cap
                )
                max_ref_cache = max(max_ref_cache, cache_cap)
                reference_denoiser_buckets.append(
                    {
                        "target_tokens": int(target_capacity),
                        "reference_tokens": ref_cap,
                        "image_capacity": img_cap,
                        "total_tokens": cache_cap,
                        "dynamic_tokens": True,
                        "cached_text_prefix": True,
                        "kv_cache_layer_order": "ping_pong",
                        "active_tokens_input": "active_image_tokens",
                        "kv_store_length_input": "kv_store_length",
                        "total_active_tokens_input": "total_active_tokens",
                        "past_seq_length_input": "past_seq_length",
                        "hmm_path": self._config_path(reference_denoiser_hmms[target_capacity]),
                    }
                )
            extra_sections["text_prefill"] = {
                "hmm_path": self._config_path(text_prefill_hmm),
                "text_tokens": self._cfg.text_sequence_length,
                "padded_tokens": padded_text,
                "cache_capacity": max_t2i_cache,
                "kv_cache_layer_order": "linear",
            }
            extra_sections["reference_text_prefill"] = {
                "hmm_path": self._config_path(reference_text_prefill_hmm),
                "prefix_tokens": self._cfg.reference_prefix_capacity,
                "padded_tokens": padded_ref,
                "cache_capacity": max_ref_cache,
                "kv_cache_layer_order": "linear",
            }
        elif dyn_denoiser is not None:
            denoiser_buckets = [
                {
                    "tokens": int(capacity),
                    "total_tokens": ceil_multiple(self._cfg.text_sequence_length + 1 + int(capacity), 512),
                    "dynamic_tokens": True,
                    "active_tokens_input": "active_tokens",
                    "hmm_path": self._config_path(denoiser_hmms[capacity]),
                }
                for capacity in sorted(dyn_denoiser, key=int)
            ]
            reference_denoiser_buckets = [
                {
                    "target_tokens": int(target_capacity),
                    "reference_tokens": ref_by_target.get(int(target_capacity), int(target_capacity)),
                    "total_tokens": ceil_multiple(
                        self._cfg.reference_prefix_capacity
                        + 1
                        + int(target_capacity)
                        + ref_by_target.get(int(target_capacity), int(target_capacity)),
                        512,
                    ),
                    "dynamic_tokens": True,
                    "active_tokens_input": "active_tokens",
                    "hmm_path": self._config_path(reference_denoiser_hmms[target_capacity]),
                }
                for target_capacity in sorted(dyn_ref, key=int)
            ]
        else:
            missing_denoiser_buckets = [
                capacity for capacity in self._cfg.image_token_buckets if capacity not in denoiser_hmms
            ]
            if missing_denoiser_buckets:
                raise RuntimeError(f"Missing denoiser HMM buckets: {missing_denoiser_buckets}")
            missing_reference_buckets = [
                target_capacity
                for target_capacity, _ in self._cfg.reference_image_token_buckets
                if target_capacity not in reference_denoiser_hmms
            ]
            if missing_reference_buckets:
                raise RuntimeError(f"Missing reference denoiser HMM buckets: {missing_reference_buckets}")

            denoiser_buckets = [
                {
                    "tokens": capacity,
                    "hmm_path": self._config_path(denoiser_hmms[capacity]),
                }
                for capacity in self._cfg.image_token_buckets
            ]
            reference_denoiser_buckets = [
                {
                    "target_tokens": target_capacity,
                    "reference_tokens": reference_capacity,
                    "hmm_path": self._config_path(reference_denoiser_hmms[target_capacity]),
                }
                for target_capacity, reference_capacity in self._cfg.reference_image_token_buckets
            ]

        manifest_components = (
            ("text_prefill", "denoiser", "reference_text_prefill", "reference_denoiser", "vision")
            if cached_denoiser is not None
            else ("denoiser", "reference_denoiser", "vision")
        )
        resolutions = [{"width": parse_size(size)[0], "height": parse_size(size)[1]} for size in self._cfg.image_sizes]
        return {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": 28,
            "default_guidance_scale": 1.0,
            "weight_manifests": {
                component: self._config_path(path)
                for component, path in artifact_registry.get_weight_manifests(manifest_components).items()
            },
            "tokenizer_dir": "tokenizer",
            "token_embedding_path": "token_embedding.safetensors",
            **extra_sections,
            "denoiser_buckets": denoiser_buckets,
            "reference_denoiser_buckets": reference_denoiser_buckets,
            "max_text_tokens": self._cfg.text_sequence_length,
            "reference_prefix_capacity": self._cfg.reference_prefix_capacity,
            "max_reference_images": self._cfg.max_reference_images,
            "patch_size": self._cfg.patch_size,
            "hidden_size": self._cfg.hidden_size,
            "head_dim": self._cfg.head_dim,
            "mrope_section": [24, 20, 20],
            "rope_theta": 5_000_000,
            "image_position_fix_point": 4096,
            "timestep_embedding": {"embedding_dim": self._cfg.timestep_frequency_dim},
            "vision": {
                "hmm_path": self._config_path(vision_hmm),
                "patch_embed_path": "vision_patch_embed.safetensors",
                "patch_size": self._cfg.vision_patch_size,
                "temporal_patch_size": self._cfg.vision_temporal_patch_size,
                "spatial_merge_size": self._cfg.vision_spatial_merge_size,
                "num_position_embeddings": self._cfg.vision_num_position_embeddings,
                "max_patch_tokens": self._cfg.vision_patch_token_capacity,
            },
            "scheduler": {
                "_class_name": "FlashFlowMatch",
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "noise_scale_start": 7.5,
                "noise_scale_end": 7.5,
                "noise_clip_std": 2.5,
                "timesteps": [
                    999,
                    987,
                    974,
                    960,
                    945,
                    929,
                    913,
                    895,
                    877,
                    857,
                    836,
                    814,
                    790,
                    764,
                    737,
                    707,
                    675,
                    640,
                    602,
                    560,
                    515,
                    464,
                    409,
                    347,
                    278,
                    199,
                    110,
                    8,
                ],
            },
            "recommended_resolutions": resolutions,
            "constraints": {
                "max_width": max(item["width"] for item in resolutions),
                "max_height": max(item["height"] for item in resolutions),
            },
        }
