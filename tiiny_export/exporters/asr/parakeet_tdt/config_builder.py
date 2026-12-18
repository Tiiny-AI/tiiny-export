"""Runtime config builder for parakeet-tdt-0.6b-v3 Craft exports.

The schema is ASR-specific (no shared LLM/VLM schema): a frontend description the
runtime implements or calls, a bucket table keyed by mel width, one decoder/joint
Craft graph, and the embedding/tokenizer assets.
"""

from __future__ import annotations

import os
from typing import Any

from tiiny_export.exporters.asr.parakeet_tdt.specs import (
    EMBEDDING_ASSET,
    HOP_LENGTH,
    LOG_GUARD_VALUE,
    N_FFT,
    N_MELS,
    NORM_EPS,
    PREEMPH,
    TOKENIZER_ASSETS,
    WIN_LENGTH,
    ParakeetTDTConfig,
)
from tiiny_export.exporters.common.component_spec import ArtifactRegistry


def _reference(path: str, output_dir: str) -> str:
    """Reference an artifact from the package as a relative path when local."""
    if not os.path.isabs(path):
        return path
    real_path = os.path.realpath(path)
    real_package = os.path.realpath(output_dir)
    if os.path.commonpath([real_path, real_package]) == real_package:
        return os.path.relpath(real_path, real_package)
    return path


class ParakeetTDTConfigBuilder:
    def __init__(
        self,
        *,
        model_name: str,
        model_type: str,
        cfg: ParakeetTDTConfig,
        output_dir: str,
        create_time: str,
    ) -> None:
        self.model_name = model_name
        self.model_type = model_type
        self.cfg = cfg
        self.output_dir = output_dir
        self.create_time = create_time

    def _graph(
        self, artifact_registry: ArtifactRegistry, component: str, key: Any, *, use_hmm: bool
    ) -> tuple[str, str]:
        """Return ``(path, kind)`` for one compiled component.

        A compiled HMM wins. Direct config-builder callers can still describe
        HMONNX graphs, while exporter packaging requires complete HMM files.
        The whole config agrees on one kind, chosen once in :meth:`build`.
        """
        if use_hmm:
            path = artifact_registry.get_hmm(component, key)
            if not path:
                raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
            return path, "hmm"
        path = artifact_registry.get_onnx(component, key)
        if not path:
            raise RuntimeError(f"Missing required HMONNX artifact for {component}[{key}]")
        return path, "hmonnx"

    def _compiled(self, artifact_registry: ArtifactRegistry, component: str, key: Any) -> bool:
        """True when the compiled HMM exists on disk.

        The registry records the *expected* ``.hmm`` path as soon as the HMONNX is
        exported, so presence in the registry says nothing; only the file does.
        """
        path = artifact_registry.get_hmm(component, key)
        if not path:
            return False
        resolved = path if os.path.isabs(path) else os.path.join(self.output_dir, path)
        return os.path.isfile(resolved)

    def _all_compiled(self, artifact_registry: ArtifactRegistry) -> bool:
        """True when every graph artifact has a compiled HMM behind it."""
        return all(self._compiled(artifact_registry, component, key) for component, key in self._graph_keys())

    def _graph_keys(self):
        yield "decoder_joint", "__default__"
        for bucket in self.cfg.buckets:
            yield "encoder", bucket.key

    def build(self, *, artifact_registry: ArtifactRegistry) -> dict[str, Any]:
        mel_onnx = artifact_registry.get_onnx("mel_frontend", "__default__")
        if not mel_onnx:
            raise RuntimeError("Missing required artifact for mel_frontend")
        use_hmm = self._all_compiled(artifact_registry)

        buckets: dict[str, dict[str, Any]] = {}
        for bucket in self.cfg.buckets:
            encoder, encoder_kind = self._graph(artifact_registry, "encoder", bucket.key, use_hmm=use_hmm)
            buckets[str(bucket.key)] = {
                "duration_seconds": bucket.duration_seconds,
                "samples": bucket.samples,
                "mel_width": bucket.mel_width,
                "encoder_frames": bucket.encoder_frames,
                "encoder_valid_frames": bucket.encoder_valid_frames,
                # Widths of the padding masks the encoder graph takes, one per
                # stride-2 stage; the runtime builds them and multiplies nothing.
                "mask_widths": list(bucket.mask_widths),
                "encoder_model_path": _reference(encoder, self.output_dir),
                "encoder_artifact_kind": encoder_kind,
            }

        decoder_joint, decoder_kind = self._graph(
            artifact_registry, "decoder_joint", "__default__", use_hmm=use_hmm
        )

        config: dict[str, Any] = {
            "model_type": self.model_type,
            "model_name": self.model_name,
            "create_time": self.create_time,
            "artifact_kind": "hmm" if use_hmm else "hmonnx",
            "sample_rate": self.cfg.sample_rate,
            # One encoder frame is 10 ms * 8; token timestamps are frame * this.
            "frame_seconds": HOP_LENGTH * 8 / self.cfg.sample_rate,
            "blank_id": self.cfg.blank_id,
            "vocab_size": self.cfg.vocab_size,
            "logits_dim": self.cfg.logits_dim,
            "head_dim": self.cfg.head_dim,
            "durations": list(self.cfg.durations),
            "max_symbols": self.cfg.max_symbols,
            "max_bucket_seconds": self.cfg.max_bucket_seconds,
            "mel": {
                # CPU ONNX artifacts are copied into the package root by name.
                "onnx": os.path.basename(mel_onnx),
                "dynamic_time": True,
                "input_name": "waveform",
                "output_names": ["mel", "mel_valid"],
                # The trailing mel frame is all-zero padding (NeMo's pad_value);
                # valid frames = floor(samples / hop_length).
                "valid_frames_formula": "samples // hop_length",
            },
            "frontend": {
                "type": "nemo_logmel",
                "sample_rate": self.cfg.sample_rate,
                "n_fft": N_FFT,
                "win_length": WIN_LENGTH,
                "hop_length": HOP_LENGTH,
                "n_mels": N_MELS,
                "fmin": 0.0,
                "fmax": self.cfg.sample_rate / 2,
                "window": "hann_periodic_false",
                "preemph": PREEMPH,
                "mag_power": 2.0,
                "mel_norm": "slaney",
                "log_guard_type": "add",
                "log_guard_value": LOG_GUARD_VALUE,
                "normalize": "per_feature",
                "norm_eps": NORM_EPS,
                "pad_value": 0.0,
            },
            "buckets": buckets,
            "decoder_joint": {
                "model_path": _reference(decoder_joint, self.output_dir),
                "artifact_kind": decoder_kind,
                "pred_hidden": self.cfg.pred_hidden,
                "pred_layers": self.cfg.pred_layers,
            },
            "embedding": {
                "path": EMBEDDING_ASSET,
                "rows": self.cfg.vocab_size + 1,
                "cols": self.cfg.pred_hidden,
                "pad_index": self.cfg.blank_id,
                "dtype": "float32",
            },
            "tokenizer": dict(TOKENIZER_ASSETS),
        }
        weight_manifests = artifact_registry.get_weight_manifests(("encoder", "decoder_joint"))
        if weight_manifests:
            config["weight_manifests"] = weight_manifests
        return config
