"""Runtime metadata for Qwen3.5 vision packages."""

from __future__ import annotations

import os
from math import isqrt

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft_vision_specs import (
    apply_dynamic_vision_config,
    qwen_capacity_and_window,
)

from .specs import Qwen3_5Config, get_vision_metadata


class Qwen3_5ConfigBuilder:
    def __init__(
        self, *, model_name: str, model_dir: str, cfg: Qwen3_5Config, output_dir: str,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.cfg = cfg
        self.output_dir = output_dir

    def _package_relative(self, path: str) -> str:
        return os.path.relpath(path, self.output_dir) if os.path.isabs(path) else path

    def _required_artifact(self, path: str | None, *, label: str) -> str:
        if not path:
            raise RuntimeError(f"Missing Craft {label}")
        return self._package_relative(path)

    def build(self, *, artifact_registry: ArtifactRegistry, text_config: dict) -> dict:
        text_config = dict(text_config)
        manifest_components = ("llm", "mtp", "vision_encoder") if self.cfg.mtp_enabled else ("llm", "vision_encoder")
        weight_manifests = {
            component: self._package_relative(path)
            for component, path in artifact_registry.get_weight_manifests(manifest_components).items()
        }
        if artifact_registry.get_craft_component("llm") is None or "llm" not in weight_manifests:
            raise RuntimeError("Missing materialized Craft llm component")
        text_config["weight_manifests"] = weight_manifests
        text_config.update(backend="craft")
        llm_modes: list[tuple[str, int]] = [
            ("prefill", max(self.cfg.input_sequence_lengths)),
            ("decode", min(self.cfg.input_sequence_lengths)),
        ]
        if self.cfg.mtp_enabled:
            verify_len = self.cfg.verify_sequence_length
            assert verify_len is not None
            llm_modes.append(("verify", verify_len))
        for mode, length in llm_modes:
            ports = artifact_registry.get_craft_port("llm", length)
            text_config[f"{mode}_ports_path"] = self._required_artifact(
                ports, label=f"llm[{length}] port metadata"
            )
        if self.cfg.mtp_enabled:
            if artifact_registry.get_craft_component("mtp") is None or "mtp" not in weight_manifests:
                raise RuntimeError("Missing materialized Craft mtp component")
            mtp_prefill = max(self.cfg.mtp_sequence_lengths)
            mtp_decode = min(self.cfg.mtp_sequence_lengths)
            mtp_catchup = self.cfg.mtp_num_draft_tokens
            if mtp_catchup not in self.cfg.mtp_sequence_lengths:
                raise RuntimeError(
                    f"MTP catchup length {mtp_catchup} must appear in mtp_sequence_lengths "
                    f"{self.cfg.mtp_sequence_lengths!r}"
                )
            verify_len = self.cfg.verify_sequence_length
            assert verify_len is not None
            text_config["mtp"] = {
                "num_draft_tokens": self.cfg.mtp_num_draft_tokens,
                "verify_length": verify_len,
                "prefill_path": self._required_artifact(
                    artifact_registry.get_hmm("mtp", mtp_prefill), label=f"mtp[{mtp_prefill}] HMM"
                ),
                "prefill_ports_path": self._required_artifact(
                    artifact_registry.get_craft_port("mtp", mtp_prefill), label=f"mtp[{mtp_prefill}] ports"
                ),
                "catchup_path": self._required_artifact(
                    artifact_registry.get_hmm("mtp", mtp_catchup), label=f"mtp[{mtp_catchup}] HMM"
                ),
                "catchup_ports_path": self._required_artifact(
                    artifact_registry.get_craft_port("mtp", mtp_catchup), label=f"mtp[{mtp_catchup}] ports"
                ),
                "decode_path": self._required_artifact(
                    artifact_registry.get_hmm("mtp", mtp_decode), label=f"mtp[{mtp_decode}] HMM"
                ),
                "decode_ports_path": self._required_artifact(
                    artifact_registry.get_craft_port("mtp", mtp_decode), label=f"mtp[{mtp_decode}] ports"
                ),
                "commit_path": self._required_artifact(
                    artifact_registry.get_hmm("gdn_commit", verify_len), label=f"gdn_commit[{verify_len}] HMM"
                ),
                "commit_ports_path": self._required_artifact(
                    artifact_registry.get_craft_port("gdn_commit", verify_len), label=f"gdn_commit[{verify_len}] ports"
                ),
            }
        metadata = get_vision_metadata(self.model_dir)
        patch_size, merge_size = metadata["patch_size"], metadata["spatial_merge_size"]
        document = {
            **text_config,
            "hf_model_path": self.model_name,
            "token_embedding_path": text_config["embedding_path"],
            "embedding_len": metadata["out_hidden_size"],
            "image_token_id": metadata["image_token_id"],
            "vision_start_token_id": metadata["vision_start_token_id"],
            "spatial_merge_size": merge_size,
            "vision_head_dim": metadata["hidden_size"] // metadata["num_heads"],
            "vision_aligned_head_dim": ((metadata["hidden_size"] // metadata["num_heads"]) + 63) // 64 * 64,
            "vision_patch_size": patch_size,
            "vision_temporal_patch_size": metadata["temporal_patch_size"],
            "supports_multi_image": True,
            "text_position_inputs": ["time_position_ids", "height_position_ids", "width_position_ids"],
            "flex_vision_attention_mask": True,
            "models": [],
        }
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
            extra_model={"num_grid_per_side": isqrt(metadata["num_position_embeddings"])},
        )
        return document
