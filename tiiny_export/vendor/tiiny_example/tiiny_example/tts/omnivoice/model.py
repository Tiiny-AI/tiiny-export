"""OmniVoice masked-diffusion TTS runtime demo for tiiny_export packages."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.tts.common.audio import load_wav


def _estimate_frames(text: str, *, frame_rate: float, minimum_frames: int) -> int:
    # Simple character/word duration heuristic (~0.18s per CJK char, ~0.075s per Latin char).
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = max(0, len(text.strip()) - cjk)
    seconds = max(1.0, cjk * 0.22 + other * 0.075 + 0.4)
    return max(minimum_frames, int(math.ceil(seconds * frame_rate)))


class OmniVoiceModel(SessionOwner):
    """OmniVoice TTS (masked diffusion denoiser + split DAC codec on NPU)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config["sample_rate"])
        self.hop_length = int(self.config["hop_length"])
        self.num_codebooks = int(self.config["num_audio_codebook"])
        self.audio_vocab_size = int(self.config["audio_vocab_size"])
        self.audio_mask_id = int(self.config["audio_mask_id"])
        self.logit_vocab_size = int(self.config["denoiser"]["logit_vocab_size"])
        self.codec_cfg = self.config["codec_decoder"]

        assets = self.config["assets"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / assets["tokenizer"]), local_files_only=True)
        with safe_open(str(self.model_dir / assets["embeddings"]), framework="pt", device="cpu") as f:
            self.text_embeddings = f.get_tensor("text_embeddings").float()
            self.audio_embeddings = f.get_tensor("audio_embeddings").float()
        with safe_open(str(self.model_dir / assets["codebooks"]), framework="pt", device="cpu") as f:
            self.codebooks = f.get_tensor("codebooks").half()

        self._ref_encoder_path = self.model_dir / assets["reference_audio_encoder_onnx"]
        self._ref_encoder = None

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            models = self.config["models"]
            self.denoiser_sessions = {
                int(size): self.open_session(self.model_dir / rel) for size, rel in models["denoiser"].items()
            }
            self.codec_head_sessions = {
                int(size): self.open_session(self.model_dir / rel) for size, rel in models["codec_head"].items()
            }
            self.codec_tail_sessions = {
                int(size): self.open_session(self.model_dir / rel) for size, rel in models["codec_tail"].items()
            }

    def _encode_reference_audio(self, ref_audio_path: str | Path) -> torch.Tensor:
        if self._ref_encoder is None:
            from tiiny_example.common.onnx_session import create_optimized_session

            self._ref_encoder = create_optimized_session(str(self._ref_encoder_path))
        wav_24k, _ = load_wav(ref_audio_path, target_sample_rate=24000)
        wav_16k, _ = load_wav(ref_audio_path, target_sample_rate=16000)
        outputs = self._ref_encoder.run(
            None,
            {
                "audio_24k": wav_24k.view(1, 1, -1).numpy().astype(np.float32),
                "audio_16k": wav_16k.view(1, -1).numpy().astype(np.float32),
            },
        )
        # [1, num_codebooks, ref_frames] -> [num_codebooks, ref_frames]
        return torch.from_numpy(outputs[0]).squeeze(0).to(torch.int64)

    def _embed_audio_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum codebook embeddings across channels: [C, T] -> [1, T, hidden]."""
        offsets = torch.arange(self.num_codebooks, dtype=torch.int64).unsqueeze(1) * self.audio_vocab_size
        return self.audio_embeddings[codes + offsets].sum(dim=0, keepdim=True)

    def _pick_denoiser_bucket(self, length: int) -> int:
        candidates = [size for size in sorted(self.denoiser_sessions) if size >= length]
        if not candidates:
            raise ValueError(f"Sequence length {length} exceeds max OmniVoice denoiser bucket")
        return candidates[0]

    def _pick_codec_bucket(self, sessions: dict[int, object], length: int) -> int:
        candidates = [size for size in sorted(sessions) if size <= length]
        if not candidates:
            raise ValueError(f"Length {length} is smaller than minimum OmniVoice codec bucket")
        return candidates[-1]

    def _denoise(
        self,
        text: str,
        *,
        frames: int,
        language: str = "None",
        instruct: str = "None",
        ref_codes: torch.Tensor | None = None,
        ref_text: str = "",
        steps: int = 32,
        guidance_scale: float = 2.0,
        seed: int = 42,
    ) -> torch.Tensor:
        has_ref = ref_codes is not None and ref_codes.numel() > 0
        prompt = (
            f"{'<|denoise|>' if has_ref else ''}"
            f"<|lang_start|>{language or 'None'}<|lang_end|>"
            f"<|instruct_start|>{instruct or 'None'}<|instruct_end|>"
            f"<|text_start|>{f'{ref_text} {text}' if has_ref else text}<|text_end|>"
        )
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        ref_frames = int(ref_codes.shape[1]) if has_ref else 0
        prefix = len(token_ids) + ref_frames
        bucket_size = self._pick_denoiser_bucket(prefix + frames)
        hidden = self.text_embeddings.shape[1]

        session = self.denoiser_sessions[bucket_size]
        embeddings = torch.zeros((2, bucket_size, hidden), dtype=torch.float16)
        embeddings[0, : len(token_ids)] = self.text_embeddings[token_ids].half()
        if has_ref:
            embeddings[0, len(token_ids) : prefix] = self._embed_audio_codes(ref_codes)[0].half()

        attention_mask = torch.full((2, 1, 1, bucket_size), -65504.0, dtype=torch.float32)
        attention_mask[0, 0, 0, : prefix + frames] = 0.0
        attention_mask[1, 0, 0, :frames] = 0.0

        target_indices = torch.zeros((2, bucket_size), dtype=torch.int32)
        target_indices[1, :] = bucket_size
        ar = torch.arange(frames, dtype=torch.int32)
        target_indices[0, :frames] = prefix + ar
        target_indices[1, :frames] = bucket_size + ar

        guidance = torch.full((1, 1, 1, self.logit_vocab_size), float(guidance_scale), dtype=torch.float32)

        tokens = torch.full((self.num_codebooks, frames), self.audio_mask_id, dtype=torch.int64)
        total_tokens = self.num_codebooks * frames
        remaining = total_tokens
        previous = 0.0
        rng = torch.Generator().manual_seed(int(seed))
        channel_bias = -torch.arange(self.num_codebooks, dtype=torch.float32).unsqueeze(1) * 5.0

        for step in range(steps):
            if remaining <= 0:
                break
            fraction = float(step + 1) / float(steps)
            time_val = 0.1 * fraction / (1.0 - 0.9 * fraction)
            delta_count = int(math.ceil(total_tokens * (time_val - previous)))
            count = remaining if step + 1 == steps else min(remaining, delta_count)
            previous = time_val
            if count <= 0:
                continue

            target_emb = self._embed_audio_codes(tokens)[0].half()
            embeddings[0, prefix : prefix + frames] = target_emb
            embeddings[1, :frames] = target_emb

            outputs = session.run_named(
                {
                    "input_embeds": embeddings,
                    "attention_mask": attention_mask,
                    "target_indices": target_indices,
                    "guidance_scale": guidance,
                },
                outputs=("token_ids", "confidence"),
            )
            cand_ids = outputs["token_ids"][0, :frames].transpose(0, 1).to(torch.int64)  # [C, frames]
            cand_conf = outputs["confidence"][0, :frames].transpose(0, 1).float()  # [C, frames]

            u = torch.empty((self.num_codebooks, frames), dtype=torch.float32).uniform_(1e-7, 1.0 - 1e-7, generator=rng)
            perturbation = channel_bias - 5.0 * torch.log(-torch.log(u))
            masked = tokens == self.audio_mask_id
            scores = torch.where(masked, cand_conf + perturbation, torch.full_like(cand_conf, float("-inf")))
            flat_scores = scores.reshape(-1)
            threshold = torch.topk(flat_scores, count).values[-1]
            unmask = masked & (scores >= threshold)
            tokens = torch.where(unmask, cand_ids, tokens)
            remaining = int((tokens == self.audio_mask_id).sum().item())

        return tokens

    def _decode_codec(self, tokens: torch.Tensor) -> torch.Tensor:
        frames = int(tokens.shape[1])
        # Lookup codebooks: [C, frames, code_width] -> [C, 1, frames, code_width]
        ch_idx = torch.arange(self.num_codebooks, dtype=torch.int64).unsqueeze(1)
        embeds = self.codebooks[ch_idx, tokens].unsqueeze(1)

        head_size = self._pick_codec_bucket(self.codec_head_sessions, frames)
        head_halo = int(self.codec_cfg["head_halo"])
        head_scale = int(self.codec_cfg["head_scale"])
        head_session = self.codec_head_sessions[head_size]

        head_chunks = []
        cursor = 0
        while cursor < frames:
            start = min(max(cursor - head_halo, 0), frames - head_size)
            end = frames if start + head_size == frames else start + head_size - head_halo
            tile = embeds[:, :, start : start + head_size, :].contiguous()
            part = head_session.run_named({"codebook_embeds": tile}, outputs=("hidden_states",))["hidden_states"]
            head_chunks.append(part[..., (cursor - start) * head_scale : (end - start) * head_scale].clone())
            cursor = end
        decoded = torch.cat(head_chunks, dim=-1)

        length = int(decoded.shape[-1])
        tail_size = self._pick_codec_bucket(self.codec_tail_sessions, length)
        tail_halo = int(self.codec_cfg["tail_halo"])
        tail_scale = int(self.codec_cfg["tail_scale"])
        tail_session = self.codec_tail_sessions[tail_size]

        wave_chunks = []
        cursor = 0
        while cursor < length:
            start = min(max(cursor - tail_halo, 0), length - tail_size)
            end = length if start + tail_size == length else start + tail_size - tail_halo
            tile = decoded[..., start : start + tail_size].contiguous()
            wave = tail_session.run_named({"hidden_states": tile}, outputs=("waveform",))["waveform"].float()
            wave_chunks.append(wave[..., (cursor - start) * tail_scale : (end - start) * tail_scale].reshape(-1))
            cursor = end
        return torch.cat(wave_chunks, dim=0)

    def generate(
        self,
        text: str,
        *,
        language: str = "None",
        instruct: str = "None",
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        ref_codes = self._encode_reference_audio(ref_audio) if ref_audio else None
        frame_rate = float(self.sample_rate) / float(self.hop_length)
        frames = _estimate_frames(
            text,
            frame_rate=frame_rate,
            minimum_frames=int(self.codec_cfg["minimum_frames"]),
        )
        tokens = self._denoise(
            text,
            frames=frames,
            language="None" if language == "auto" else language,
            instruct=instruct or "None",
            ref_codes=ref_codes,
            ref_text=ref_text,
            steps=32 if steps is None else int(steps),
            guidance_scale=2.0 if guidance_scale is None else float(guidance_scale),
            seed=seed,
        )
        waveform = self._decode_codec(tokens)
        return waveform, self.sample_rate
