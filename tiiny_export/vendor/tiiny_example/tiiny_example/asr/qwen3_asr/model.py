"""Craft-native runtime wrapper for Qwen3-ASR and Qwen3-ForcedAligner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiiny_example.asr.common.audio import extract_whisper_features, load_wav
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler


def _qwen3_asr_feat_len(mel_frames: int) -> int:
    rem = mel_frames % 100
    after_1 = (rem - 1) // 2 + 1
    after_2 = (after_1 - 1) // 2 + 1
    after_3 = (after_2 - 1) // 2 + 1
    return after_3 + (mel_frames // 100) * 13


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


class Qwen3ASRModel(SessionOwner):
    """Run Qwen3-ASR (0.6B/1.7B) or Qwen3-ForcedAligner Craft graphs on NPU."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tok_dir = _resolve_asset(self.model_dir, self.config.get("hf_model_dir") or ".")
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        self.embeddings = load_file(str(_resolve_asset(self.model_dir, self.config["token_embedding_path"])))["weight"]
        self.context_length = int(self.config["context_length"])
        self.prefill_length = int(self.config["prefill_length"])
        self.timestamp_token_id = int(self.config.get("timestamp_token_id", 151705))
        self.timestamp_segment_ms = int(self.config.get("timestamp_segment_time", 80))

        self.eos_ids = {151643, 151645}
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))
        audio_tok_ids = self.tokenizer.encode("<|audio_pad|>", add_special_tokens=False)
        if len(audio_tok_ids) != 1:
            raise ValueError("Expected single <|audio_pad|> token in Qwen3-ASR tokenizer")
        self.audio_token_id = int(audio_tok_ids[0])

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.encoders = sorted(
                [
                    (int(entry["audio_length"]), self.open_session(self.model_dir / entry["encoder_model_path"]))
                    for entry in self.config["models"]
                ],
                key=lambda item: item[0],
            )
            if "thinker_model_path" in self.config:
                self.prefill = self.open_session(self.model_dir / self.config["thinker_model_path"])
                self.decode = None
            else:
                self.prefill = self.open_session(self.model_dir / self.config["thinker_model_prefill_path"])
                self.decode = self.open_session(
                    self.model_dir / self.config["thinker_model_decode_path"],
                    dummy_all_caches=True,
                )
                self.prefill.bind_shared_caches(self.decode)

    def _encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = extract_whisper_features(waveform, sample_rate=16000, num_mel_bins=128)
        mel_frames = int(mel.shape[1])
        valid_tokens = _qwen3_asr_feat_len(mel_frames)

        bucket_len, encoder = next(
            ((length, sess) for length, sess in self.encoders if mel_frames <= length),
            self.encoders[-1],
        )
        used_frames = min(mel_frames, bucket_len)
        padded_tokens = _qwen3_asr_feat_len(bucket_len)
        active_tokens = min(valid_tokens, padded_tokens)

        feats = torch.zeros((128, bucket_len), dtype=torch.float16)
        feats[:, :used_frames] = mel[:, :used_frames].half()
        inf_mask = torch.full((1, 1, 1, padded_tokens), -65504.0, dtype=torch.float16)
        inf_mask[..., :active_tokens] = 0.0

        audio_embeds = encoder.forward({"input_features": feats, "inf_mask": inf_mask}, outputs=["audio_embeds"])[0]
        return audio_embeds[:, :active_tokens, :]

    @torch.inference_mode()
    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "",
        prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 42,
    ) -> tuple[str, float]:
        waveform, sr = load_wav(audio_path, target_sample_rate=16000)
        audio_seconds = float(waveform.numel()) / float(sr)
        audio_embeds = self._encode_audio(waveform)
        num_audio = int(audio_embeds.shape[1])

        text_prompt = (
            f"<|im_start|>system\n{prompt}<|im_end|>\n"
            f"<|im_start|>user\n<|audio_start|>{'<|audio_pad|>' * num_audio}<|audio_end|><|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if language and self.decode is not None:
            text_prompt += f"language {language}<asr_text>"

        input_ids = self.tokenizer.encode(text_prompt, add_special_tokens=False)
        if len(input_ids) >= self.context_length:
            raise ValueError(f"Prompt length {len(input_ids)} exceeds context_length {self.context_length}")

        hidden_size = int(self.embeddings.shape[1])
        prompt_embeds = self.embeddings[torch.tensor(input_ids, dtype=torch.long)].unsqueeze(0).clone()
        audio_positions = [idx for idx, tok in enumerate(input_ids) if tok == self.audio_token_id]
        if len(audio_positions) != num_audio:
            raise ValueError(f"Expected {num_audio} <|audio_pad|> positions, found {len(audio_positions)}")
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

        if self.decode is None:
            assert logits is not None
            ts_positions = [idx for idx, tok in enumerate(input_ids) if tok == self.timestamp_token_id]
            pred_bins = torch.argmax(logits[0, ts_positions], dim=-1).tolist() if ts_positions else []
            ms_values = [f"{int(b) * self.timestamp_segment_ms}ms" for b in pred_bins]
            return " ".join(ms_values), audio_seconds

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

        raw = self.tokenizer.decode(generated, skip_special_tokens=True).replace("\x00", "")
        raw = re.sub(r"<\|[^|]+\|>", "", raw).strip()
        if "<asr_text>" in raw:
            raw = raw.split("<asr_text>", 1)[1].strip()
        return raw, audio_seconds
