"""Craft-native runtime wrapper for MOSS-Transcribe-Diarize."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import Qwen2TokenizerFast

from tiiny_example.asr.common.audio import extract_whisper_features, load_wav
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler


_DEFAULT_PROMPT = (
    "Transcribe the audio. For each segment, start with the timestamp and speaker ID "
    "([S01], [S02], [S03], ...), then the spoken text, and end with the segment timestamp."
)


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


class MossTranscribeDiarizeModel(SessionOwner):
    """Run MOSS-Transcribe-Diarize Craft audio encoder and LLM graphs on NPU."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tok_dir = _resolve_asset(self.model_dir, self.config.get("tokenizer_dir") or ".")
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(tok_dir))
        self.embeddings = load_file(str(_resolve_asset(self.model_dir, self.config["token_embedding_path"])))["weight"]

        self.audio_token_id = int(self.config.get("audio_token_id", 151671))
        self.audio_merge_size = int(self.config.get("audio_merge_size", 4))
        self.audio_tokens_per_second = float(self.config.get("audio_tokens_per_second", 12.5))
        self.time_marker_every = int(self.config.get("time_marker_every_seconds", 5))
        self.enable_time_marker = bool(self.config.get("enable_time_marker", True))
        self.sampling_rate = int(self.config.get("sampling_rate", 16000))
        self.chunk_samples = int(self.config.get("audio_chunk_samples", 480000))
        self.num_mel_bins = int(self.config.get("input_feature_shape", [1, 80, 3000])[1])
        self.context_length = int(self.config["context_length"])

        self.eos_ids = {151643, 151645}
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        im_end = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(im_end) == 1:
            self.eos_ids.add(int(im_end[0]))

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            profiles = sorted(self.config["encoder_transformer_profiles"], key=lambda p: int(p["encoder_length"]))
            self.encoders = [(p, self.open_session(self.model_dir / p["model_path"])) for p in profiles]
            prefills = sorted(self.config["thinker_model_prefill_paths"], key=lambda p: int(p["input_length"]))
            self.prefill_length = int(prefills[-1]["input_length"])
            self.prefill = self.open_session(self.model_dir / prefills[-1]["model_path"])
            self.decode = self.open_session(
                self.model_dir / self.config["thinker_model_decode_path"],
                dummy_all_caches=True,
            )
            self.prefill.bind_shared_caches(self.decode)

    def _encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        chunks_embeds: list[torch.Tensor] = []
        for start in range(0, max(1, int(waveform.numel())), self.chunk_samples):
            chunk = waveform[start : start + self.chunk_samples]
            valid_mel_frames = max(1, math.ceil(int(chunk.numel()) / 160))
            valid_enc_pos = (valid_mel_frames + 1) // 2
            mel = extract_whisper_features(
                chunk,
                sample_rate=self.sampling_rate,
                num_mel_bins=self.num_mel_bins,
                n_fft=400,
                hop_length=160,
                chunk_samples=self.chunk_samples,
            )
            profile, encoder = next(
                ((p, sess) for p, sess in self.encoders if valid_enc_pos <= int(p["encoder_length"])),
                self.encoders[-1],
            )
            enc_len = int(profile["encoder_length"])
            used_pos = min(valid_enc_pos, enc_len)
            feats = torch.zeros((1, self.num_mel_bins, enc_len * 2), dtype=torch.float16)
            copy_mel = min(int(mel.shape[1]), enc_len * 2)
            feats[:, :, :copy_mel] = mel[:, :copy_mel].half()
            attn_mask = torch.full((1, 1, 1, enc_len), -65504.0, dtype=torch.float16)
            attn_mask[..., :used_pos] = 0.0

            emb = encoder.forward({"input_features": feats, "attention_mask": attn_mask}, outputs=["audio_embeds"])[0]
            valid_tokens = max(1, (used_pos + self.audio_merge_size - 1) // self.audio_merge_size)
            chunks_embeds.append(emb[:, :valid_tokens, :])
        return torch.cat(chunks_embeds, dim=1)

    def _build_audio_span_ids(self, num_audio: int) -> list[int]:
        if not self.enable_time_marker or num_audio == 0 or self.time_marker_every <= 0:
            return [self.audio_token_id] * num_audio
        tokens_per_marker = int(self.audio_tokens_per_second * self.time_marker_every)
        if tokens_per_marker <= 0:
            return [self.audio_token_id] * num_audio
        duration = num_audio / self.audio_tokens_per_second
        span: list[int] = []
        consumed = 0
        for sec in range(self.time_marker_every, int(duration) + 1, self.time_marker_every):
            pos = (sec // self.time_marker_every) * tokens_per_marker
            if pos > consumed:
                span.extend([self.audio_token_id] * (pos - consumed))
                consumed = pos
            for ch in str(sec):
                span.extend(self.tokenizer.encode(ch, add_special_tokens=False))
        if num_audio > consumed:
            span.extend([self.audio_token_id] * (num_audio - consumed))
        return span

    @torch.inference_mode()
    def transcribe(
        self,
        audio_path: str | Path,
        *,
        prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> tuple[str, float]:
        waveform, sr = load_wav(audio_path, target_sample_rate=self.sampling_rate)
        audio_seconds = float(waveform.numel()) / float(sr)
        audio_embeds = self._encode_audio(waveform)
        num_audio = int(audio_embeds.shape[1])

        prefix_ids = self.tokenizer.encode(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|>",
            add_special_tokens=False,
        )
        audio_span = self._build_audio_span_ids(num_audio)
        suffix_ids = self.tokenizer.encode(
            f"<|audio_end|>\n{prompt.strip() or _DEFAULT_PROMPT}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        input_ids = prefix_ids + audio_span + suffix_ids
        if len(input_ids) >= self.context_length:
            raise ValueError(f"Prompt length {len(input_ids)} exceeds context_length {self.context_length}")

        hidden_size = int(self.embeddings.shape[1])
        prompt_embeds = self.embeddings[torch.tensor(input_ids, dtype=torch.long)].unsqueeze(0).clone()
        audio_positions = [idx for idx, tok in enumerate(input_ids) if tok == self.audio_token_id]
        prompt_embeds[0, audio_positions] = audio_embeds[0].to(prompt_embeds.dtype)

        self.prefill.reset_caches()
        past_len = 0
        logits = None
        total = int(prompt_embeds.shape[1])
        chunk_buf = torch.zeros((1, self.prefill_length, hidden_size), dtype=prompt_embeds.dtype)
        for start in range(0, total, self.prefill_length):
            end = min(start + self.prefill_length, total)
            cur = end - start
            chunk_buf.zero_()
            chunk_buf[:, :cur, :] = prompt_embeds[:, start:end, :]
            logits = self.prefill.forward(
                [chunk_buf, torch.tensor([past_len], dtype=torch.int32), torch.tensor([cur], dtype=torch.int32)],
                outputs=["logits"],
            )[0]
            past_len += cur

        sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)
        generated: list[int] = []
        next_tok = int(sampler(logits).item())
        for _ in range(max_tokens):
            if next_tok in self.eos_ids or past_len >= self.context_length:
                break
            generated.append(next_tok)
            tok_embed = self.embeddings[next_tok].view(1, 1, hidden_size)
            logits = self.decode.forward(
                [tok_embed, torch.tensor([past_len], dtype=torch.int32), torch.tensor([1], dtype=torch.int32)],
                outputs=["logits"],
            )[0]
            past_len += 1
            next_tok = int(sampler(logits).item())

        text = self.tokenizer.decode(generated, skip_special_tokens=True).replace("\x00", "").strip()
        return text, audio_seconds
