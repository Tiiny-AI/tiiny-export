"""Runtime metadata builder for Qwen4-MoE Craft packages."""

from __future__ import annotations

import json
import os
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import (
    apply_dynamic_vision_config,
    qwen_capacity_and_window,
)

from .specs import Qwen4MoeConfig, get_vision_metadata


class Qwen4MoeConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_dir: str,
        cfg: Qwen4MoeConfig,
        output_dir: str,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.cfg = cfg
        self.output_dir = output_dir

    def _package_relative(self, path: str) -> str:
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    def build(
        self,
        *,
        artifact_registry: ArtifactRegistry,
        text_config: dict,
        ple_assets: dict[str, str] | None = None,
    ) -> dict:
        text_config = dict(text_config)
        vision_meta = get_vision_metadata(self.model_dir)
        manifest_components = ("llm", "vision_encoder") if vision_meta is not None else ("llm",)
        weight_manifests = {
            component: self._package_relative(path)
            for component, path in artifact_registry.get_weight_manifests(manifest_components).items()
        }
        if artifact_registry.get_craft_component("llm") is None or "llm" not in weight_manifests:
            raise RuntimeError("Missing materialized Craft llm component")
        text_config["weight_manifests"] = weight_manifests
        text_config.update(backend="craft", model_family="qwen4_moe")

        for mode, length in (
            ("prefill", max(self.cfg.input_sequence_lengths)),
            ("decode", min(self.cfg.input_sequence_lengths)),
        ):
            ports = artifact_registry.get_craft_port("llm", length)
            if not ports:
                raise RuntimeError(f"Missing Craft llm[{length}] port metadata")
            text_config[f"{mode}_ports_path"] = self._package_relative(ports)

        raw_cfg = json.loads((Path(self.model_dir) / "config.json").read_text(encoding="utf-8"))
        text_raw = raw_cfg.get("text_config", raw_cfg)
        hidden_size = int(text_raw["hidden_size"])
        hc_count = int(text_raw.get("hc_count", 4))
        ple_conv_kernel = int(text_raw.get("ple_conv_kernel_size", 4))
        ngram_size = int(text_raw.get("ngram_size", 3))

        document: dict = {
            **text_config,
            "hf_model_path": self.model_name,
            "token_embedding_path": text_config["embedding_path"],
            "embedding_len": hidden_size,
            "hc_count": hc_count,
            "ple_conv_state_len": (ple_conv_kernel - 1) * ngram_size,
            "text_position_inputs": ["time_position_ids", "height_position_ids", "width_position_ids"],
            "models": [],
        }
        if ple_assets:
            document.update(ple_assets)

        if vision_meta is not None:
            patch_size, merge_size = vision_meta["patch_size"], vision_meta["spatial_merge_size"]
            document.update(
                {
                    "image_token_id": vision_meta["image_token_id"],
                    "vision_start_token_id": vision_meta["vision_start_token_id"],
                    "spatial_merge_size": merge_size,
                    "vision_head_dim": vision_meta["hidden_size"] // vision_meta["num_heads"],
                    "vision_aligned_head_dim": ((vision_meta["hidden_size"] // vision_meta["num_heads"]) + 63)
                    // 64
                    * 64,
                    "vision_patch_size": patch_size,
                    "vision_temporal_patch_size": vision_meta["temporal_patch_size"],
                    "supports_multi_image": True,
                    "flex_vision_attention_mask": True,
                }
            )
            max_patches, patch_cap, window = qwen_capacity_and_window(
                image_sizes=self.cfg.image_sizes,
                patch_size=patch_size,
                merge_size=merge_size,
            )
            apply_dynamic_vision_config(
                document,
                artifact_registry=artifact_registry,
                output_dir=self.output_dir,
                family="qwen_vl",
                patch_capacity=patch_cap,
                window=window,
                max_patch_tokens=max_patches,
                max_image_tokens=max_patches // merge_size**2,
                extra_model={"num_grid_per_side": isqrt(vision_meta["num_position_embeddings"])},
            )
        return document
