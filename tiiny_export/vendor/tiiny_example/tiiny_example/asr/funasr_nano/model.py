"""Craft-native runtime wrapper for Fun-ASR-Nano and Fun-ASR-MLT-Nano."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiiny_example.asr.common.audio import extract_funasr_features, load_wav
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _task_prompt(language: str, custom_prompt: str) -> str:
    if custom_prompt:
        return custom_prompt
    lang = language.strip().lower()
    if not lang or lang in {"auto", "none"}:
        return "Speech transcription:"
    mapping = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean"}
    return f"Transcribe speech into {mapping.get(lang, language)}:"


class FunASRNanoModel(SessionOwner):
    """Run Fun-ASR-Nano / Fun-ASR-MLT-Nano Craft encoder and LLM graphs on NPU."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tok_dir = _resolve_asset(self.model_dir, self.config.get("tokenizer_dir") or ".")
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        self.embeddings = load_file(str(_resolve_asset(self.model_dir, self.config["token_embedding_path"])))["weight"]
        self.context_length = int(self.config["context_length"])
        self.prefill_length = int(self.config["prefill_length"])

        self.eos_ids = {151643, 151645}
        if self.tokenizer.eos_token_id is not None:
            self.eos_ids.add(int(self.tokenizer.eos_token_id))

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            encoders = []
            for entry in self.config["models"]:
                sess = self.open_session(self.model_dir / entry["audio_encoder_hmm_path"])
                seq_len = int(sess.input_shape("xs_pad")[1])
                encoders.append((seq_len, sess))
            self.encoders = sorted(encoders, key=lambda item: item[0])
            self.prefill = self.open_session(self.model_dir / self.config["prefill_hmm_path"])
            self.decode = self.open_session(
                self.model_dir / self.config["decode_hmm_path"],
                dummy_all_caches=True,
            )
            self.prefill.bind_shared_caches(self.decode)

    def _encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        features = extract_funasr_features(waveform)
        num_frames = int(features.shape[0])
        seq_len, encoder = next(
            ((length, sess) for length, sess in self.encoders if num_frames <= length),
            self.encoders[-1],
        )
        valid = min(num_frames, seq_len)

        xs_pad = torch.zeros((1, seq_len, int(features.shape[1])), dtype=torch.float16)
        xs_pad[0, :valid] = features[:valid].half()
        zero_mask = torch.zeros((1, seq_len, 1), dtype=torch.float16)
        zero_mask[0, :valid, 0] = 1.0
        inf_mask = torch.full((1, 1, 1, seq_len), -65504.0, dtype=torch.float16)
        inf_mask[..., :valid] = 0.0

        audio_embeds = encoder.forward(
            {"xs_pad": xs_pad, "zero_mask": zero_mask, "inf_mask": inf_mask},
            outputs=["audio_embeds"],
        )[0]
        return audio_embeds[:, :valid, :]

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

        prefix_text = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{_task_prompt(language, prompt)}"
        )
        suffix_text = "<|im_end|>\n<|im_start|>assistant\n"
        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix_text, add_special_tokens=False)
        total = len(prefix_ids) + num_audio + len(suffix_ids)
        if total >= self.context_length:
            raise ValueError(f"Prompt length {total} exceeds context_length {self.context_length}")

        hidden_size = int(self.embeddings.shape[1])
        prefix_emb = self.embeddings[torch.tensor(prefix_ids, dtype=torch.long)].unsqueeze(0)
        suffix_emb = self.embeddings[torch.tensor(suffix_ids, dtype=torch.long)].unsqueeze(0)
        prompt_embeds = torch.cat([prefix_emb, audio_embeds.to(prefix_emb.dtype), suffix_emb], dim=1)

        self.prefill.reset_caches()
        past_len = 0
        logits = None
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

        raw = self.tokenizer.decode(generated, skip_special_tokens=True).replace("\x00", "")
        raw = re.sub(r"<\|[^|]+\|>", "", raw).strip()
        return raw, audio_seconds
