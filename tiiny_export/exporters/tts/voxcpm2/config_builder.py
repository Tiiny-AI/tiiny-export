"""Build VoxCPM2 runtime configuration from recorded artifacts."""

from __future__ import annotations

import os

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.runtime_config import RuntimeConfigBuilder
from tiiny_export.exporters.tts.voxcpm2.specs import FSQ_READOUT_FILE, MODELS, VoxCPM2Config


class VoxCPM2ConfigBuilder(RuntimeConfigBuilder):
    """Builds the runtime ``config.json`` for VoxCPM2."""

    def __init__(
        self,
        model_type: str,
        output_dir: str | None = None,
        *,
        tokenizer_dir: str | None = None,
    ) -> None:
        self._cfg: VoxCPM2Config = MODELS[model_type]
        self._model_type = model_type
        self._output_dir = output_dir
        self._tokenizer_dir = tokenizer_dir or model_type

    @property
    def model_name(self) -> str:
        return self._model_type

    @property
    def model_type(self) -> str:
        return self._model_type

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict:
        """Assemble the runtime config from recorded component artifacts."""
        paths: dict[tuple[str, object], str] = {}
        for component in artifact_registry.list_components():
            for key, path in artifact_registry.get_hmm_map(component).items():
                if self._output_dir and os.path.isabs(path):
                    path = os.path.relpath(path, self._output_dir)
                paths[component, key] = path

        prefill_seq_len = max(self._cfg.input_sequence_lengths)
        decode_seq_len = min(self._cfg.input_sequence_lengths)
        feat_lengths = self._cfg.feat_encoder_sequence_lengths
        feat_paths = {str(length): paths[("feat_encoder", length)] for length in feat_lengths}

        result = {
            "tokenizer_dir": self._tokenizer_dir,
            "embedding_path": "base_lm_token_embedding.safetensors",
            "context_length": self._cfg.context_length,
            "prefill_length": prefill_seq_len,
            "base_lm": {
                "prefill_path": paths.get(("text_llm_base_lm", prefill_seq_len), ""),
                "decode_path": paths.get(("text_llm_base_lm", decode_seq_len), ""),
            },
            "residual_lm": {
                "readout_path": FSQ_READOUT_FILE,
                "prefill_path": paths.get(("text_llm_residual_lm", prefill_seq_len), ""),
                "decode_path": paths.get(("text_llm_residual_lm", decode_seq_len), ""),
            },
            "feat_encoder": {
                "bucket_paths": feat_paths,
            },
            "dit": {
                "path": paths.get(("dit", "__default__"), ""),
            },
            "audio_vae": {
                "encoder_path": paths.get(("audio_vae_encoder", "__default__"), ""),
                "encoder_chunk_patches": self._cfg.audio_vae_encoder_patch_chunk_size,
                "decoder_path": paths.get(("audio_vae_decoder", "__default__"), ""),
            },
        }
        weight_manifests = artifact_registry.get_weight_manifests(
            (
                "text_llm_base_lm",
                "text_llm_residual_lm",
                "feat_encoder",
                "dit",
                "audio_vae_encoder",
                "audio_vae_decoder",
            )
        )
        if weight_manifests:
            result["weight_manifests"] = {
                name: (os.path.relpath(path, self._output_dir) if self._output_dir and os.path.isabs(path) else path)
                for name, path in weight_manifests.items()
            }
        return result
