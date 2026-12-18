"""Craft-native runtime wrapper for NVIDIA Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import load_file

from tiiny_example.asr.common.audio import load_wav
from tiiny_example.common.onnx_session import create_optimized_session
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _valid_stage_lengths(valid_mel_frames: int) -> tuple[int, int, int]:
    lengths = []
    cur = valid_mel_frames
    for _ in range(3):
        cur = (cur + 2 - 3) // 2 + 1
        lengths.append(cur)
    return lengths[0], lengths[1], lengths[2]


class ParakeetTDTModel(SessionOwner):
    """Run Parakeet-TDT CPU mel frontend + Craft FastConformer encoder & LSTM+TDT decoder."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config["sample_rate"])
        self.blank_id = int(self.config["blank_id"])
        self.logits_dim = int(self.config["logits_dim"])
        self.durations = [int(d) for d in self.config["durations"]]
        self.max_symbols = int(self.config.get("max_symbols", 10))
        self.pred_layers = int(self.config["decoder_joint"]["pred_layers"])
        self.pred_hidden = int(self.config["decoder_joint"]["pred_hidden"])

        mel_cfg = self.config["mel"]
        self.mel_input_name = str(mel_cfg["input_name"])
        self.mel_output_names = list(mel_cfg["output_names"])
        self.mel_session = create_optimized_session(str(_resolve_asset(self.model_dir, mel_cfg["onnx"])))

        self.embeddings = load_file(
            str(_resolve_asset(self.model_dir, self.config["embedding"]["path"]))
        )["weight"].to(torch.float16)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(_resolve_asset(self.model_dir, self.config["tokenizer"]["spm"])))

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            buckets_raw = sorted(self.config["buckets"].values(), key=lambda b: int(b["mel_width"]))
            self.buckets = [
                (b, self.open_session(self.model_dir / b["encoder_model_path"])) for b in buckets_raw
            ]
            self.decoder_joint = self.open_session(self.model_dir / self.config["decoder_joint"]["model_path"])

    def _build_masks(self, bucket: dict[str, Any], valid_mel_frames: int) -> tuple[torch.Tensor, ...]:
        mel_width = int(bucket["mel_width"])
        w1, w2, w3 = (int(w) for w in bucket["mask_widths"])
        l1, l2, l3 = _valid_stage_lengths(valid_mel_frames)

        def _prefix(shape: tuple[int, ...], valid: int) -> torch.Tensor:
            buf = torch.zeros(shape, dtype=torch.float16)
            buf.view(-1)[:valid] = 1.0
            return buf

        att_bias = torch.full((1, 1, w3, w3), -65504.0, dtype=torch.float16)
        att_bias[..., :l3, :l3] = 0.0
        return (
            _prefix((1, mel_width, 1), valid_mel_frames),
            _prefix((1, w1, 1), l1),
            _prefix((1, w2, 1), l2),
            _prefix((1, w3, 1), l3),
            _prefix((1, 1, w3), l3),
            att_bias,
        )

    @torch.inference_mode()
    def transcribe(self, audio_path: str | Path) -> tuple[str, float]:
        waveform, sr = load_wav(audio_path, target_sample_rate=self.sample_rate)
        audio_seconds = float(waveform.numel()) / float(sr)
        if waveform.numel() == 0:
            return "", 0.0

        mel_np, mel_valid_np = self.mel_session.run(
            self.mel_output_names,
            {self.mel_input_name: waveform.unsqueeze(0).numpy().astype(np.float32)},
        )
        mel = torch.from_numpy(mel_np)
        mel_width = int(mel.shape[-1])
        mv = np.asarray(mel_valid_np)
        raw_valid = int(round(float(mv.sum()))) if mv.size > 1 else int(mv.reshape(-1)[0])
        valid_mel_frames = max(1, min(mel_width, raw_valid))

        bucket, encoder = next(
            ((b, sess) for b, sess in self.buckets if mel_width <= int(b["mel_width"])),
            self.buckets[-1],
        )
        bucket_width = int(bucket["mel_width"])
        used_mel = min(mel_width, bucket_width)
        valid_mel = min(valid_mel_frames, bucket_width)
        padded_mel = torch.zeros((1, int(mel.shape[1]), bucket_width), dtype=torch.float16)
        padded_mel[:, :, :used_mel] = mel[:, :, :used_mel].half()

        keep_mel, keep_s1, keep_s2, keep_s3, keep_conv, att_bias = self._build_masks(bucket, valid_mel)
        enc_proj = encoder.forward(
            [padded_mel, keep_mel, keep_s1, keep_s2, keep_s3, keep_conv, att_bias],
            outputs=["enc_proj"],
        )[0]

        valid_frames = (valid_mel + 7) // 8
        hidden = torch.zeros((self.pred_layers, 1, self.pred_hidden), dtype=torch.float16)
        cell = torch.zeros((self.pred_layers, 1, self.pred_hidden), dtype=torch.float16)

        token_ids: list[int] = []
        last_tok = self.blank_id
        time_idx = 0
        last_frame = -1
        emitted_at_frame = 0

        while time_idx < valid_frames:
            emb = self.embeddings[last_tok].view(1, 1, self.pred_hidden)
            enc_frame = enc_proj[:, time_idx : time_idx + 1, :].to(torch.float16)
            logits, h_out, c_out = self.decoder_joint.forward(
                [emb, enc_frame, hidden, cell],
                outputs=["logits", "h_out", "c_out"],
            )
            flat_logits = logits.reshape(-1)[: self.logits_dim].float()
            token = int(torch.argmax(flat_logits[: self.blank_id + 1]).item())
            dur_idx = int(torch.argmax(flat_logits[self.blank_id + 1 :]).item())
            duration = int(self.durations[dur_idx])

            if token == self.blank_id:
                time_idx += max(duration, 1)
                continue

            hidden, cell = h_out, c_out
            last_tok = token
            token_ids.append(token)
            if time_idx == last_frame:
                emitted_at_frame += 1
            else:
                last_frame = time_idx
                emitted_at_frame = 1

            if duration > 0:
                time_idx += duration
                emitted_at_frame = 0
            elif emitted_at_frame >= self.max_symbols:
                time_idx += 1
                emitted_at_frame = 0

        text = self.sp.decode(token_ids).strip() if token_ids else ""
        return text, audio_seconds
