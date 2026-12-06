"""Publish packed vision inputs and hybrid decoder state contracts."""

from __future__ import annotations

import os

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import MiniCPMOcrConfig, read_metadata


VISION_INPUT_NAMES = ["pixel_values", "position_ids", "attention_mask"]
LLM_INPUT_NAMES = ["inputs_embeds", "position_ids", "past_seq_length", "current_input_length", "linear_attn_mask"] + [
    f"{name}_{i}"
    for name, count in (
        ("past_key_cache", 6),
        ("past_value_cache", 6),
        ("past_conv_cache", 18),
        ("past_recurrent_state", 18),
    )
    for i in range(count)
]


class MiniCPMOcrConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_dir: str,
        cfg: MiniCPMOcrConfig,
        output_dir: str,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.cfg = cfg
        self.output_dir = output_dir

    def _relpath(self, path: str) -> str:
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    def build(self, *, artifact_registry: ArtifactRegistry, text_config: dict) -> dict:
        metadata = read_metadata(self.model_dir)
        config, vision, text = metadata["config"], metadata["vision"], metadata["text"]
        models = []
        for capacity in self.cfg.vision_patch_capacities:
            path = artifact_registry.get_hmm("vision_encoder", capacity)
            if not path:
                raise RuntimeError(f"Missing required HMM artifact for vision_encoder[{capacity}]")
            port_path = artifact_registry.get_craft_port("vision_encoder", capacity)
            if not port_path:
                raise RuntimeError(f"Missing Craft vision_encoder[{capacity}] port metadata")
            models.append(
                {
                    "max_patch_tokens": capacity,
                    "max_image_tokens": capacity // 4,
                    "hmm_vision_path": self._relpath(path),
                    "vision_ports_path": self._relpath(port_path),
                }
            )
        types = text["layer_types"]
        conv_dim = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
        conv_dim += text["linear_num_value_heads"] * text["linear_value_head_dim"]
        packages = artifact_registry.get_weight_packages()
        for comp in ("vision_encoder", "llm"):
            if comp not in packages or artifact_registry.get_craft_component(comp) is None:
                raise RuntimeError(f"Missing materialized Craft {comp} component")
        return {
            **text_config,
            "model_type": "minicpm_ocr",
            "hf_model_path": self.model_name,
            "token_embedding_path": text_config["embedding_path"],
            "embedding_len": text["hidden_size"],
            "image_token_id": config["image_token_id"],
            "downsample_mode": "4x",
            "vision_patch_size": vision["patch_size"],
            "vision_position_grid": vision["image_size"] // vision["patch_size"],
            "vision_head_dim": vision["hidden_size"] // vision["num_attention_heads"],
            "vision_aligned_head_dim": ((vision["hidden_size"] // vision["num_attention_heads"] + 63) // 64) * 64,
            "vision_input_names": VISION_INPUT_NAMES,
            "vision_patch_order": "2x2_window_major",
            "vision_pixel_layout": "1,3,patch_size,max_patch_tokens*patch_size",
            "vision_attention_mask": "additive_key_padding_0_or_dtype_min",
            "vision_output_valid_rows": "grid_h*grid_w/4",
            "image_processor": metadata["processor"],
            "supports_multi_image": True,
            "text_position_inputs": ["position_ids"],
            "llm_input_order": LLM_INPUT_NAMES,
            "llm_prefill_output_order": ["logits"] + [f"conv_cache_out_{i}" for i in range(18)],
            "llm_decode_output_order": ["logits"]
            + [f"conv_cache_out_{i}" for i in range(18)]
            + [f"recurrent_state_out_{i}" for i in range(18)],
            "full_attention_layer_indices": [i for i, kind in enumerate(types) if kind == "full_attention"],
            "linear_attention_layer_indices": [i for i, kind in enumerate(types) if kind == "linear_attention"],
            "kv_cache_shape": [1, text["num_key_value_heads"], self.cfg.context_length, text["head_dim"]],
            "conv_cache_shape": [1, conv_dim, text["linear_conv_kernel_dim"]],
            "recurrent_state_shape": [
                1,
                text["linear_num_value_heads"],
                text["linear_key_head_dim"],
                text["linear_value_head_dim"],
            ],
            "cache_dtype": "float16",
            "cache_update": {
                "kv": "in_place",
                "prefill_recurrent": "in_place",
                "decode_recurrent": "explicit_output",
                "conv": "explicit_output",
            },
            "models": models,
            "backend": "craft",
            "vision_weight_package_path": self._relpath(packages["vision_encoder"]["index"]),
            "weight_packages": {
                comp: self._relpath(packages[comp]["index"]) for comp in ("vision_encoder", "llm")
            },
        }
