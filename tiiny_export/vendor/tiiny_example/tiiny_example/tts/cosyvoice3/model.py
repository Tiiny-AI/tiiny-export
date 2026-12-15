"""Fun-CosyVoice3 RL TTS runtime demo for tiiny_export Craft packages."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from tiiny_example.common.onnx_session import create_optimized_session
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler
from tiiny_example.tts.common.audio import load_wav


class CosyVoice3Model(SessionOwner):
    """Fun-CosyVoice3 RL (Qwen2 speech LM + 10-step Flow DiT + HiFT vocoder on NPU)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.lang_cfg = self.config["language"]
        self.flow_cfg = self.config["flow"]
        self.hift_cfg = self.config["hift"]
        self.ref_cfg = self.config["reference"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir / self.config["tokenizer_dir"]), local_files_only=True
        )
        with safe_open(str(self.model_dir / self.config["embeddings_path"]), framework="pt", device="cpu") as f:
            self.text_emb = f.get_tensor("text").half()
            self.speech_emb = f.get_tensor("speech").half()
        with safe_open(str(self.model_dir / self.hift_cfg["nsf_path"]), framework="pt", device="cpu") as f:
            self.nsf_weight = f.get_tensor("weight").float()
            self.nsf_bias = f.get_tensor("bias").float()

        self.conditioning_onnx = create_optimized_session(str(self.model_dir / self.flow_cfg["conditioning_path"]))
        self.f0_onnx = create_optimized_session(str(self.model_dir / self.hift_cfg["f0_path"]))
        self._speaker_onnx = None
        self._speech_tok_onnx = None

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.lm_prefill = self.open_session(self.model_dir / self.lang_cfg["prefill_path"])
            self.lm_decode = self.open_session(
                self.model_dir / self.lang_cfg["decode_path"], dummy_all_caches=True
            )
            self.lm_prefill.bind_shared_caches(self.lm_decode)

            self.flow_sessions = {
                int(k): self.open_session(self.model_dir / v) for k, v in self.flow_cfg["bucket_paths"].items()
            }
            self.hift = self.open_session(self.model_dir / self.hift_cfg["path"])

    def _prepare_reference(self, ref_audio: str | Path) -> tuple[np.ndarray, list[int]]:
        """Extract CAMPPlus speaker embedding and speech tokens from a 16 kHz reference WAV."""
        if self._speaker_onnx is None:
            self._speaker_onnx = create_optimized_session(str(self.model_dir / self.ref_cfg["speaker_path"]))
        if self._speech_tok_onnx is None:
            self._speech_tok_onnx = create_optimized_session(str(self.model_dir / self.ref_cfg["tokenizer_path"]))

        wav_16k, _ = load_wav(ref_audio, target_sample_rate=int(self.ref_cfg.get("input_sample_rate", 16000)))
        max_samples = int(self.ref_cfg.get("max_seconds", 30)) * 16000
        wav_16k = wav_16k[:max_samples]

        # 80-bin log-mel for CAMPPlus (400-sample FFT, 160 hop)
        window = torch.hann_window(400)
        stft = torch.stft(
            wav_16k.unsqueeze(0), n_fft=400, hop_length=160, win_length=400, window=window, return_complex=True
        )
        power = stft.abs().pow(2)
        mel = F.interpolate(power, size=power.shape[-1], mode="nearest")[:, :80, :]
        feat = torch.log(mel.clamp(min=1e-6)).transpose(1, 2)
        feat = feat - feat.mean(dim=1, keepdim=True)
        spk_in = self._speaker_onnx.get_inputs()[0].name
        speaker = self._speaker_onnx.run(None, {spk_in: feat.numpy().astype(np.float32)})[0]

        # 128-bin Whisper-style log-mel for speech_tokenizer_v3
        stft_w = torch.stft(
            wav_16k.unsqueeze(0), n_fft=400, hop_length=160, win_length=400, window=window, return_complex=True
        )
        spec_w = stft_w.abs().pow(2)[:, :128, :]
        mel_w = torch.log10(spec_w.clamp(min=1e-10))
        mel_w = torch.maximum(mel_w, mel_w.max() - 8.0)
        mel_w = (mel_w + 4.0) / 4.0
        tok_inputs = self._speech_tok_onnx.get_inputs()
        tok_feed = {tok_inputs[0].name: mel_w.numpy().astype(np.float32)}
        if len(tok_inputs) > 1:
            tok_feed[tok_inputs[1].name] = np.array([mel_w.shape[-1]], dtype=np.int32)
        ref_tokens = self._speech_tok_onnx.run(None, tok_feed)[0].reshape(-1).astype(np.int64).tolist()
        return speaker.astype(np.float32), ref_tokens

    def _generate_speech_tokens(
        self,
        text: str,
        *,
        ref_text: str = "",
        ref_tokens: list[int] | None = None,
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> list[int]:
        lcfg = self.lang_cfg
        body = f"{ref_text}{text}" if ref_text else text
        prompt_text = f"You are a helpful assistant.<|endofprompt|>{body}"
        text_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)

        rows = [
            self.speech_emb[int(lcfg["sos_token_id"])].unsqueeze(0),
            self.text_emb[text_ids],
            self.speech_emb[int(lcfg["task_token_id"])].unsqueeze(0),
        ]
        if ref_tokens:
            rows.append(self.speech_emb[ref_tokens])
        prompt_embeds = torch.cat(rows, dim=0).unsqueeze(0)

        for name in self.lm_prefill.cache_names:
            self.lm_prefill.zero_input(name)

        prefill_len = int(lcfg["prefill_length"])
        total = int(prompt_embeds.shape[1])
        logits = None
        for offset in range(0, total, prefill_len):
            cur = min(prefill_len, total - offset)
            chunk = torch.zeros((1, prefill_len, prompt_embeds.shape[2]), dtype=torch.float16)
            chunk[:, :cur] = prompt_embeds[:, offset : offset + cur]
            out = self.lm_prefill.run_named(
                {
                    "inputs_embeds": chunk,
                    "valid": torch.tensor([offset], dtype=torch.int32),
                    "current": torch.tensor([cur], dtype=torch.int32),
                },
                outputs=("hidden", "logits"),
            )
            logits = out["logits"]

        vocab_size = int(lcfg["speech_vocab_size"])
        eos_id = int(lcfg["eos_token_id"])
        sampling = lcfg.get("sampling", {})
        sampler = Sampler(
            temperature=1.0,
            top_k=int(sampling.get("top_k", 25)),
            top_p=float(sampling.get("top_p", 0.8)),
            seed=seed,
        )
        limit = min(int(lcfg["context_length"]) - total - 1, 512 if max_tokens is None else int(max_tokens))

        generated: list[int] = []
        valid_len = total
        for _ in range(max(1, limit)):
            assert logits is not None
            token = int(sampler(logits.reshape(-1)[: vocab_size + 3]).item())
            if token == eos_id or token >= vocab_size:
                break
            generated.append(token)
            out = self.lm_decode.run_named(
                {
                    "inputs_embeds": self.speech_emb[token].view(1, 1, -1),
                    "valid": torch.tensor([valid_len], dtype=torch.int32),
                    "current": torch.tensor([1], dtype=torch.int32),
                },
                outputs=("hidden", "logits"),
            )
            logits = out["logits"]
            valid_len += 1
        return generated

    def _run_flow(self, speech_tokens: list[int], speaker: np.ndarray, *, seed: int = 42) -> torch.Tensor:
        tokens_arr = np.array([speech_tokens], dtype=np.int64)
        mu_np, spk_np = self.conditioning_onnx.run(None, {"tokens": tokens_arr, "speaker_embedding": speaker})
        mu = torch.from_numpy(mu_np).float()  # [1, 80, frames]
        spk = torch.from_numpy(spk_np).float()  # [1, 80]
        total_frames = int(mu.shape[2])

        bucket = next((b for b in sorted(self.flow_sessions) if b >= total_frames), max(self.flow_sessions))
        session = self.flow_sessions[bucket]
        rng = torch.Generator().manual_seed(int(seed))
        cache_len = int(self.flow_cfg["cache_length"])

        for name in session.cache_names:
            session.zero_input(name)
        for in_name, _ in session.port_map.state_output_pairs:
            session.model.zero_input(in_name)
        session.reset_state()

        mels: list[torch.Tensor] = []
        for offset in range(0, total_frames, bucket):
            cur = min(bucket, total_frames - offset)
            mu_chunk = torch.zeros((1, 80, bucket), dtype=torch.float16)
            mu_chunk[:, :, :cur] = mu[:, :, offset : offset + cur].half()
            noise = torch.randn((1, 80, bucket), generator=rng, dtype=torch.float32).half()
            cond = torch.zeros((1, 80, bucket), dtype=torch.float16)
            mask = torch.zeros((1, 1, bucket), dtype=torch.float16)
            mask[:, :, :cur] = 1.0
            attn_mask = torch.full((2, 1, bucket, cache_len), -65504.0, dtype=torch.float16)
            attn_mask[:, :, :cur, : offset + cur] = 0.0

            out = session.run_named(
                {
                    "noise": noise,
                    "mu": mu_chunk,
                    "cond": cond,
                    "speaker": spk.half(),
                    "mask": mask,
                    "attention_mask": attn_mask,
                    "valid": torch.tensor([offset], dtype=torch.int32),
                    "current": torch.tensor([cur], dtype=torch.int32),
                },
                outputs=("mel",),
            )["mel"]
            mels.append(out[:, :, :cur].float())
        return torch.cat(mels, dim=2)

    def _run_hift(self, mel: torch.Tensor, *, seed: int = 42) -> torch.Tensor:
        hcfg = self.hift_cfg
        f0_np = self.f0_onnx.run(None, {"mel": mel.numpy().astype(np.float32)})[0]
        f0 = torch.from_numpy(f0_np).float().reshape(1, 1, -1)
        mel_hop = int(hcfg["mel_hop"])
        stft_size = int(hcfg["stft_size"])
        stft_hop = int(hcfg["stft_hop"])
        harmonics = int(hcfg["harmonics"])
        total_mel = int(mel.shape[2])

        # Upsample F0 and synthesize NSF harmonic source waveform
        f0_up = F.interpolate(f0, size=total_mel * mel_hop, mode="linear", align_corners=False).reshape(-1)
        uv = (f0_up > float(hcfg["voiced_threshold"])).float()
        rad = (f0_up / float(self.sample_rate)) % 1.0
        harm_idx = torch.arange(1, harmonics + 2, dtype=torch.float32).unsqueeze(1)
        phase = torch.cumsum(rad.unsqueeze(0) * harm_idx, dim=1) * (2.0 * math.pi)
        rng = torch.Generator().manual_seed(int(seed))
        noise = torch.randn(phase.shape, generator=rng) * float(hcfg["noise_std"])
        sines = torch.sin(phase) * float(hcfg["sine_amplitude"]) * uv.unsqueeze(0) + noise
        source = torch.tanh(F.linear(sines.T, self.nsf_weight, self.nsf_bias)).reshape(-1)

        # Source STFT -> [1, 18, T_stft]
        hann = torch.hann_window(stft_size)
        src_stft = torch.stft(
            source.unsqueeze(0),
            n_fft=stft_size,
            hop_length=stft_hop,
            win_length=stft_size,
            window=hann,
            return_complex=True,
        )
        src_spec = torch.cat([src_stft.real, src_stft.imag], dim=1)

        win_frames = int(hcfg["window_frames"])
        chunk_frames = int(hcfg["chunk_frames"])
        left_ctx = int(hcfg["left_context_frames"])
        stft_per_mel = mel_hop // stft_hop
        spec_parts: list[torch.Tensor] = []

        cursor = 0
        while cursor < total_mel:
            start = max(0, cursor - left_ctx)
            end = min(total_mel, start + win_frames)
            valid = end - start
            mel_in = torch.zeros((1, 80, win_frames), dtype=torch.float16)
            mel_in[:, :, :valid] = mel[:, :, start:end].half()

            s_start = start * stft_per_mel
            s_len = win_frames * stft_per_mel + 1
            src_in = torch.zeros((1, src_spec.shape[1], s_len), dtype=torch.float16)
            avail = min(s_len, src_spec.shape[2] - s_start)
            if avail > 0:
                src_in[:, :, :avail] = src_spec[:, :, s_start : s_start + avail].half()

            out_spec = self.hift.run_named({"mel": mel_in, "source_spectrum": src_in}, outputs=("spectrum",))[
                "spectrum"
            ].float()
            keep_end = min(total_mel, cursor + chunk_frames)
            rel_s = (cursor - start) * stft_per_mel
            rel_e = (keep_end - start) * stft_per_mel + (1 if keep_end == total_mel else 0)
            spec_parts.append(out_spec[:, :, rel_s:rel_e])
            cursor = keep_end

        full_spec = torch.cat(spec_parts, dim=2)
        bins = stft_size // 2 + 1
        mag = torch.exp(full_spec[:, :bins, :]).clamp(max=100.0)
        phase_out = torch.sin(full_spec[:, bins:, :])
        complex_spec = torch.polar(mag, phase_out)
        audio = torch.istft(
            complex_spec,
            n_fft=stft_size,
            hop_length=stft_hop,
            win_length=stft_size,
            window=hann,
            length=total_mel * mel_hop,
        ).reshape(-1)
        limit = float(hcfg.get("audio_limit", 0.99))
        return audio.clamp(-limit, limit)

    def generate(
        self,
        text: str,
        *,
        ref_audio: str | Path | None = None,
        ref_text: str = "",
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        if ref_audio is not None:
            speaker, ref_tokens = self._prepare_reference(ref_audio)
        else:
            speaker = np.zeros((1, 192), dtype=np.float32)
            ref_tokens = []
        speech_tokens = self._generate_speech_tokens(
            text, ref_text=ref_text, ref_tokens=ref_tokens, max_tokens=max_tokens, seed=seed
        )
        if not speech_tokens:
            return torch.zeros(0, dtype=torch.float32), self.sample_rate
        mel = self._run_flow(speech_tokens, speaker, seed=seed)
        waveform = self._run_hift(mel, seed=seed)
        return waveform, self.sample_rate
