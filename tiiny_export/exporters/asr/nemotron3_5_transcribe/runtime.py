# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified: standalone static export adapters; see ../NOTICE.txt (runtime: NOTICE.txt).
"""CPU input/fusion helpers for the offline package (no xhquant or NeMo dependency)."""

import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def normalize_mel(mel):
    x = mel.float()
    mean = x[..., :1] + (x - x[..., :1]).mean(-1, keepdim=True)
    std = ((x - mean).square().sum(-1, keepdim=True) / max(x.shape[-1] - 1, 1)).sqrt()
    return (x - mean) / (std + 1e-5)


def prepare_encoder_inputs(mel, valid_frames, bucket, config, *, normalize):
    """Receive unnormalized log-mel [1,128,T]; normalize BEFORE bucket padding."""
    if mel.ndim != 3 or mel.shape[:2] != (1, 128) or not 0 < valid_frames <= min(bucket, mel.shape[-1]):
        raise ValueError("Expected one nonempty mel sequence fitting the selected bucket")
    if bucket % 512:
        raise ValueError("Mel buckets must be multiples of 512")
    x = mel[..., :valid_frames].float()
    if normalize:
        x = normalize_mel(x)
    x = F.pad(x, (0, bucket - valid_frames))
    length, valid = bucket // 8, (valid_frames + 7) // 8
    mask = torch.zeros(1, 1, 1, length)
    mask[..., valid:] = -65504
    inputs = dict(
        stacked_mel=x.transpose(1, 2).reshape(1, length, 1024).half(),
        attention_mask=mask.half(),
    )
    return inputs, valid


class AudioRuntime:
    def __init__(self, asset_path, head_onnx_path=None):
        self.weights = load_file(str(asset_path))
        self.head_onnx_path = None if head_onnx_path is None else str(head_onnx_path)
        self._head_session = None

    def _head_probs(self, encoder_features):
        if self._head_session is None:
            if self.head_onnx_path is None:
                raise RuntimeError("AudioRuntime requires the diar_head ONNX path")
            import onnxruntime as ort

            self._head_session = ort.InferenceSession(
                self.head_onnx_path, providers=["CPUExecutionProvider"]
            )
        actual = self._head_session.run(None, {"encoder_features": encoder_features.numpy()})[0]
        return torch.from_numpy(actual)

    def mel(self, waveform, sample_rate=16000, *, max_seconds=30):
        """NeMo eval frontend: constant STFT padding, no dither, floor(N / hop) valid frames."""
        x = torch.as_tensor(waveform, dtype=torch.float32)
        if x.ndim != 1 or sample_rate != 16000 or not 160 <= x.numel() <= min(max_seconds, 3600) * 16000:
            raise ValueError("Input must be mono 16 kHz and fit the selected duration limit; resample on the host")
        x = torch.cat((x[:1], x[1:] - 0.97 * x[:-1]))
        spectrum = (
            torch.stft(
                x, 512, 160, 400, window=self.weights["window"], center=True, pad_mode="constant", return_complex=True
            )
            .abs()
            .square()
        )
        features = torch.log(self.weights["mel_filters"] @ spectrum + 2**-24)
        valid = waveform.numel() // 160 if isinstance(waveform, torch.Tensor) else len(waveform) // 160
        return features[..., :valid], valid

    def speaker_embedding(self, encoder_features, valid_frames, *, threshold=0.5):
        """Run the dynamic head on the valid prefix, then threshold and project the slots."""
        if not 0 < valid_frames <= encoder_features.shape[1]:
            raise ValueError("Invalid encoder length")
        w = self.weights
        x = encoder_features[:, :valid_frames].float().contiguous()
        probs = self._head_probs(x)
        features = (probs > threshold).float()
        features = F.layer_norm(features, (8,), w["diar_norm.weight"], w["diar_norm.bias"], 1e-5)
        infusion = features @ w["speaker_kernel"]
        return F.pad(infusion, (0, 0, 0, encoder_features.shape[1] - valid_frames)).half(), probs


def splice_audio_embeddings(token_ids, embedding_weight, audio_embeddings, audio_token_id=131072):
    """Replace one audio placeholder with valid audio frames; never look up its out-of-vocabulary ID."""
    ids = torch.as_tensor(token_ids, dtype=torch.long).flatten()
    positions = (ids == audio_token_id).nonzero().flatten()
    if positions.numel() != 1:
        raise ValueError("Offline prompt must contain exactly one audio placeholder")
    position = int(positions[0])
    before, after = ids[:position], ids[position + 1 :]
    if torch.any(ids[ids != audio_token_id] >= embedding_weight.shape[0]) or torch.any(ids < 0):
        raise ValueError("Prompt contains an unsupported token ID")
    return torch.cat(
        (embedding_weight[before][None], audio_embeddings.to(embedding_weight.dtype), embedding_weight[after][None]),
        dim=1,
    )
