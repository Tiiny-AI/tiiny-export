from __future__ import annotations

import os
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import dynamic_component_keys
from tiiny_export.exporters.image_gen.sensenova.specs import MODELS, SenseNovaExportConfig


class SenseNovaConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None) -> None:
        self._model_type = model_type
        self._cfg: SenseNovaExportConfig = MODELS[model_type]
        self._output_dir = output_dir

    def _config_path(self, path: str) -> str:
        if self._output_dir and os.path.isabs(path):
            return os.path.relpath(path, self._output_dir)
        return path

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        cfg = self._cfg

        def graph(component: str, key="__default__") -> str:
            path = artifact_registry.get_hmm(component, key)
            if not path:
                raise RuntimeError(f"Missing SenseNova {component}/{key} HMM")
            if "_cachewrite" in os.path.basename(path):
                raise RuntimeError("SenseNova target requires read-only KVCache graphs")
            return self._config_path(path)

        def cpu(component: str) -> str:
            path = artifact_registry.get_onnx(component, "__default__")
            if not path:
                raise RuntimeError(f"Missing SenseNova {component} CPU ONNX")
            return os.path.basename(path)

        target = "image_llm_core" if cfg.use_pixel_head else "denoiser"
        packages = artifact_registry.get_weight_manifests(
            ("text_prefill", "text_decode", "image_condition_prefill", target)
        )
        if len(set(packages.values())) != 1:
            raise RuntimeError("SenseNova components must share one extracted weight package")
        manifests = {"unified_model": next(iter(packages.values()))}
        if not manifests:
            raise RuntimeError("SenseNova requires extracted shared weights")
        config = {
            "model_type": self._model_type,
            "model_name": model_name,
            "default_steps": cfg.default_steps,
            "default_guidance_scale": cfg.default_guidance_scale,
            "template": "neo1_0",
            "tokenizer_dir": "tokenizer",
            "token_embedding_path": "token_embedding.safetensors",
            "rotary_embedding_path": "rotary_embedding.safetensors",
            "weight_manifests": {key: self._config_path(path) for key, path in manifests.items()},
            "text": {
                "prefill_length": cfg.text_sequence_length,
                "max_length": cfg.max_text_tokens,
                "max_decode_tokens": cfg.max_decode_tokens,
                "prefill_hmm_path": graph("text_prefill"),
                "decode_hmm_path": graph("text_decode"),
            },
            "kv_cache": {
                "capacity": cfg.cache_capacity,
                "layers": cfg.num_layers,
                "num_key_value_heads": cfg.num_kv_heads,
                "head_dim": cfg.head_dim,
            },
            "reference": {
                "embedder_onnx_path": cpu("image_condition_embedder"),
                "prefill_hmm_path": graph("image_condition_prefill"),
                "prefill_length": cfg.reference_max_pixels // (cfg.patch_size * cfg.merge_size) ** 2,
                "max_tokens": cfg.reference_image_token_capacity,
                "max_images": cfg.max_reference_images,
                "max_pixels": cfg.reference_max_pixels,
            },
            "image": {
                "patch_size": cfg.patch_size,
                "merge_size": cfg.merge_size,
                "min_size": min(min(width, height) for width, height in cfg.resolutions),
                "max_size": max(max(width, height) for width, height in cfg.resolutions),
                "max_tokens": cfg.max_image_tokens,
                "embedder_onnx_path": cpu("image_embedder"),
            },
            "resolutions": [
                {"width": width, "height": height}
                for width, height in cfg.resolutions
                if width % (cfg.patch_size * cfg.merge_size) == 0 and height % (cfg.patch_size * cfg.merge_size) == 0
            ],
            "scheduler": {"_class_name": "SenseNovaFlowMatchEulerScheduler", "shift": 3.0},
            "timestep_epsilon": 0.05,
            "noise_scale": 1.0,
            "noise_scale_mode": "resolution",
            "noise_scale_base_image_seq_len": 64,
            "noise_scale_max_value": cfg.noise_scale_max_value,
        }
        dyn_keys = dynamic_component_keys(artifact_registry, target, Path(self._output_dir or "."))
        if cfg.use_pixel_head:
            config["pixel_head_onnx_path"] = cpu("pixel_head")
            if dyn_keys is not None:
                config["image_llm_core_buckets"] = [
                    {
                        "tokens": int(capacity),
                        "hmm_path": graph("image_llm_core", capacity),
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                        "window_tokens": 512,
                    }
                    for capacity in sorted(int(k) for k in dyn_keys)
                ]
                config["image"]["max_tokens"] = max(int(k) for k in dyn_keys)
            else:
                config["image_llm_core_buckets"] = [
                    {"tokens": capacity, "hmm_path": graph("image_llm_core", capacity)}
                    for capacity in cfg.image_llm_buckets
                ]
        else:
            if dyn_keys is not None:
                config["denoiser_buckets"] = [
                    {
                        "tokens": int(capacity),
                        "hmm_path": graph("denoiser", capacity),
                        "dynamic_tokens": True,
                        "active_tokens_input": "active_tokens",
                        "window_tokens": 512,
                    }
                    for capacity in sorted(int(k) for k in dyn_keys)
                ]
                config["image"]["max_tokens"] = max(int(k) for k in dyn_keys)
            else:
                config["denoiser_buckets"] = [
                    {"tokens": capacity, "hmm_path": graph("denoiser", capacity)}
                    for capacity in cfg.image_token_buckets
                ]
        return config
