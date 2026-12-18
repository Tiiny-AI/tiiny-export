"""Craft-native runtime wrapper for Whisper-large-v3-turbo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiiny_example.asr.common.audio import extract_whisper_features, load_wav
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


class WhisperModel(SessionOwner):
    """Run Whisper-large-v3-turbo Craft encoder and decoder graphs on NPU."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tok_dir = _resolve_asset(self.model_dir, self.config.get("tokenizer_dir") or ".")
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        self.embeddings = load_file(str(_resolve_asset(self.model_dir, self.config["token_embedding_path"])))["weight"]

        self.num_mel_bins = int(self.config["num_mel_bins"])
        self.n_fft = int(self.config["n_fft"])
        self.hop_length = int(self.config["hop_length"])
        self.mel_frames = int(self.config["mel_frames"])
        self.sampling_rate = int(self.config["sampling_rate"])
        self.encoder_positions = int(self.config["encoder_positions"])
        self.encoder_valid_positions = int(self.config["encoder_valid_positions"])
        self.decoder_prefill_length = int(self.config["decoder_prefill_length"])
        self.decoder_layers = int(self.config["decoder_layers"])
        self.cache_length = int(self.config["cache_length"])

        self.decoder_start_token_id = int(self.config["decoder_start_token_id"])
        self.eos_token_id = int(self.config["eos_token_id"])
        self.no_timestamps_token_id = int(self.config["no_timestamps_token_id"])
        self.timestamp_begin_token_id = int(self.config["timestamp_begin_token_id"])
        self.max_length = int(self.config.get("max_length", 448))
        self.task_to_id: dict[str, int] = dict(self.config.get("task_to_id") or {})
        self.lang_to_id: dict[str, int] = dict(self.config.get("lang_to_id") or {})
        self.suppress_tokens = [int(t) for t in self.config.get("suppress_tokens") or ()]
        self.begin_suppress_tokens = [int(t) for t in self.config.get("begin_suppress_tokens") or ()]

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.encoder = self.open_session(self.model_dir / self.config["encoder_model_path"])
            self.prefill = self.open_session(self.model_dir / self.config["decoder_prefill_path"])
            self.decode = self.open_session(
                self.model_dir / self.config["decoder_decode_path"],
                dummy_all_caches=True,
            )
            self.prefill.bind_shared_caches(self.decode)

        self._cross_key_phys = [phys for role, phys, _ in self.prefill.port_map.cache_ports if role == "cross_key"]
        self._cross_val_phys = [phys for role, phys, _ in self.prefill.port_map.cache_ports if role == "cross_value"]
        self._dec_cross_key_phys = [phys for role, phys, _ in self.decode.port_map.cache_ports if role == "cross_key"]
        self._dec_cross_val_phys = [phys for role, phys, _ in self.decode.port_map.cache_ports if role == "cross_value"]

    def _encode_chunk(self, chunk: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        mel = extract_whisper_features(
            chunk,
            sample_rate=self.sampling_rate,
            num_mel_bins=self.num_mel_bins,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            chunk_samples=self.mel_frames * self.hop_length,
        )
        padded_frames = self.encoder_positions * 2
        feats = torch.zeros((1, self.num_mel_bins, padded_frames), dtype=torch.float16)
        feats[:, :, : self.mel_frames] = mel[:, : self.mel_frames].half()

        enc_mask = torch.zeros((1, 1, 1, self.encoder_positions), dtype=torch.float16)
        enc_mask[..., self.encoder_valid_positions :] = -65504.0
        out_names = [f"cross_key_{i}" for i in range(self.decoder_layers)] + [
            f"cross_value_{i}" for i in range(self.decoder_layers)
        ]
        outputs = self.encoder.forward(
            {"input_features": feats, "attention_mask": enc_mask},
            outputs=out_names,
        )
        return outputs[: self.decoder_layers], outputs[self.decoder_layers :]

    def _load_cross_kv(self, cross_keys: list[torch.Tensor], cross_values: list[torch.Tensor]) -> None:
        for i in range(self.decoder_layers):
            self.prefill.set_input(self._cross_key_phys[i], cross_keys[i])
            self.prefill.set_input(self._cross_val_phys[i], cross_values[i])
            self.decode.set_input(self._dec_cross_key_phys[i], cross_keys[i])
            self.decode.set_input(self._dec_cross_val_phys[i], cross_values[i])

    def _resolve_language_token(self, language: str, cross_mask: torch.Tensor) -> int | None:
        if language:
            key = language.strip().lower()
            for candidate in (f"<|{key}|>", key):
                if candidate in self.lang_to_id:
                    return int(self.lang_to_id[candidate])
            raise ValueError(f"Unsupported Whisper language: {language!r}")
        if not self.lang_to_id:
            return None
        sot_buf = torch.zeros(
            (1, self.decoder_prefill_length, int(self.embeddings.shape[1])),
            dtype=self.embeddings.dtype,
        )
        sot_buf[0, 0] = self.embeddings[self.decoder_start_token_id]
        logits = self.prefill.forward(
            [sot_buf, torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), cross_mask],
            outputs=["logits"],
        )[0]
        scores = logits[0, 0].float()
        lang_ids = list(self.lang_to_id.values())
        best = max(lang_ids, key=lambda tid: float(scores[tid].item()))
        return int(best)

    def _mask_scores(self, logits: torch.Tensor, *, is_first: bool, timestamps: bool) -> torch.Tensor:
        scores = logits.float().clone()
        if self.suppress_tokens:
            scores[..., self.suppress_tokens] = float("-inf")
        if is_first and self.begin_suppress_tokens:
            scores[..., self.begin_suppress_tokens] = float("-inf")
        if not timestamps and self.timestamp_begin_token_id < scores.shape[-1]:
            scores[..., self.timestamp_begin_token_id :] = float("-inf")
        return scores

    @torch.inference_mode()
    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "",
        task: str = "transcribe",
        timestamps: bool = False,
        max_tokens: int = 448,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> tuple[str, float]:
        waveform, sr = load_wav(audio_path, target_sample_rate=self.sampling_rate)
        audio_seconds = float(waveform.numel()) / float(sr)
        chunk_samples = self.mel_frames * self.hop_length
        hidden_size = int(self.embeddings.shape[1])

        cross_mask = torch.zeros((1, 1, 1, self.encoder_positions), dtype=torch.float16)
        cross_mask[..., self.encoder_valid_positions :] = -65504.0
        sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)

        segments: list[str] = []
        for start_sample in range(0, max(1, int(waveform.numel())), chunk_samples):
            chunk = waveform[start_sample : start_sample + chunk_samples]
            cross_keys, cross_values = self._encode_chunk(chunk)

            self.prefill.reset_caches()
            self._load_cross_kv(cross_keys, cross_values)

            lang_tok = self._resolve_language_token(language, cross_mask)
            if not language and lang_tok is not None:
                self.prefill.reset_caches()
                self._load_cross_kv(cross_keys, cross_values)

            prefix = [self.decoder_start_token_id]
            if lang_tok is not None:
                prefix.append(lang_tok)
            if task in self.task_to_id:
                prefix.append(int(self.task_to_id[task]))
            if not timestamps:
                prefix.append(self.no_timestamps_token_id)

            prefill_buf = torch.zeros((1, self.decoder_prefill_length, hidden_size), dtype=self.embeddings.dtype)
            prefill_buf[0, : len(prefix)] = self.embeddings[torch.tensor(prefix, dtype=torch.long)]
            logits = self.prefill.forward(
                [
                    prefill_buf,
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([len(prefix)], dtype=torch.int32),
                    cross_mask,
                ],
                outputs=["logits"],
            )[0]
            past_len = len(prefix)

            sampler.reset()
            generated: list[int] = []
            step_budget = min(max_tokens, self.max_length - len(prefix), self.cache_length - len(prefix))
            scores = self._mask_scores(logits, is_first=True, timestamps=timestamps)
            next_tok = int(sampler(scores).item())
            for _ in range(max(0, step_budget)):
                if next_tok == self.eos_token_id:
                    break
                generated.append(next_tok)
                tok_embed = self.embeddings[next_tok].view(1, 1, hidden_size)
                logits = self.decode.forward(
                    [
                        tok_embed,
                        torch.tensor([past_len], dtype=torch.int32),
                        torch.tensor([1], dtype=torch.int32),
                        cross_mask,
                    ],
                    outputs=["logits"],
                )[0]
                past_len += 1
                scores = self._mask_scores(logits, is_first=False, timestamps=timestamps)
                next_tok = int(sampler(scores).item())

            piece = self.tokenizer.decode(
                generated,
                skip_special_tokens=not timestamps,
                clean_up_tokenization_spaces=False,
            ).strip()
            if piece:
                segments.append(piece)

        return " ".join(segments).strip(), audio_seconds
