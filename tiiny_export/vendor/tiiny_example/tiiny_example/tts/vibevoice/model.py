"""VibeVoice-1.5B TTS runtime demo for tiiny_export Craft packages."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.tts.common.audio import load_wav


class VibeVoiceModel(SessionOwner):
    """VibeVoice-1.5B (Qwen2 language model + fused DPM-Solver++ diffusion + streaming codec on NPU)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        self.samples_per_frame = int(self.config.get("samples_per_frame", 3200))
        self.cache_capacity = int(self.config["execution"]["language_cache_capacity"])

        assets = self.config["assets"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / assets["tokenizer"]), local_files_only=True)
        with safe_open(str(self.model_dir / assets["token_embedding"]), framework="pt", device="cpu") as f:
            self.token_embedding = f.get_tensor("weight").half()
        norm = json.loads((self.model_dir / assets["latent_normalization"]).read_text(encoding="utf-8"))
        self.speech_scaling_factor = float(norm["speech_scaling_factor"])
        self.speech_bias_factor = float(norm["speech_bias_factor"])
        self.special = json.loads((self.model_dir / assets["special_tokens"]).read_text(encoding="utf-8"))

        comps = self.config["components"]
        self.logit_token_ids = list(comps["language_model"]["logit_token_ids"])
        prefill_map = comps["language_model"]["prefill_hmm"]
        self.prefill_length = max(int(k) for k in prefill_map)

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.lm_prefill = self.open_session(self.model_dir / prefill_map[str(self.prefill_length)])
            self.lm_pos = self.open_session(self.model_dir / comps["language_model"]["hmm"], dummy_all_caches=True)
            self.lm_prefill.bind_shared_caches(self.lm_pos)
            self.lm_neg = self.open_session(self.model_dir / comps["language_model"]["hmm"])

            self.diffusion = self.open_session(self.model_dir / comps["diffusion_sampler"]["hmm"])
            self.acoustic_connector = self.open_session(self.model_dir / comps["acoustic_connector"]["hmm"])
            self.acoustic_encoder = self.open_session(self.model_dir / comps["acoustic_tokenizer.encoder"]["hmm"])
            self.speech_feedback = self.open_session(self.model_dir / comps["speech_feedback"]["hmm"])
            self.acoustic_decoder = self.open_session(self.model_dir / comps["acoustic_tokenizer.decoder"]["hmm"])

    def _reset_streaming(self, session) -> None:
        for in_name, _ in session.port_map.state_output_pairs:
            session.model.zero_input(in_name)
        session.reset_state()

    def _encode_reference_voice(self, ref_audio: str | Path) -> torch.Tensor:
        wav, _ = load_wav(ref_audio, target_sample_rate=self.sample_rate)
        self._reset_streaming(self.acoustic_encoder)
        enc_in = self.acoustic_encoder.logical_input_names[0]
        enc_out = self.acoustic_encoder.logical_output_names[0]
        conn_in = self.acoustic_connector.logical_input_names[0]
        conn_out = self.acoustic_connector.logical_output_names[0]

        n_frames = max(1, int(math.ceil(wav.numel() / self.samples_per_frame)))
        padded = torch.zeros(n_frames * self.samples_per_frame, dtype=torch.float32)
        padded[: wav.numel()] = wav
        feats = []
        for idx in range(n_frames):
            frame = padded[idx * self.samples_per_frame : (idx + 1) * self.samples_per_frame].view(1, 1, -1)
            latent = self.acoustic_encoder.run_named({enc_in: frame}, outputs=(enc_out,))[enc_out].float()
            normed = (latent.reshape(1, 1, -1) + self.speech_bias_factor) * self.speech_scaling_factor
            feat = self.acoustic_connector.run_named({conn_in: normed.half()}, outputs=(conn_out,))[conn_out]
            feats.append(feat.reshape(1, 1, -1).half())
        return torch.cat(feats, dim=1)

    def _build_prompt(self, text: str, ref_audio: str | Path | None = None) -> torch.Tensor:
        tokens: list[int] = []
        spans: list[tuple[int, torch.Tensor]] = []

        def _append(s: str) -> None:
            tokens.extend(self.tokenizer.encode(s, add_special_tokens=False))

        _append(
            " Transform the text provided by various speakers into speech output, "
            "utilizing the distinct voice of each respective speaker.\n"
        )
        if ref_audio is not None:
            voice_feat = self._encode_reference_voice(ref_audio)
            _append(" Voice input:\n Speaker 0:")
            tokens.append(int(self.special["speech_start_id"]))
            spans.append((len(tokens), voice_feat))
            tokens.extend([int(self.special["speech_diffusion_id"])] * int(voice_feat.shape[1]))
            tokens.append(int(self.special["speech_end_id"]))
            _append("\n")
        _append(f" Text input:\n Speaker 0:{text}\n Speech output:\n")
        tokens.append(int(self.special["speech_start_id"]))

        embeds = self.token_embedding[tokens].unsqueeze(0).clone()
        for pos, feat in spans:
            embeds[:, pos : pos + feat.shape[1]] = feat
        return embeds

    def _run_lm(self, session, embeds: torch.Tensor, past: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = session.input_shape("inputs_embeds")[1]
        if embeds.shape[1] < seq_len:
            padded = torch.zeros((1, seq_len, embeds.shape[2]), dtype=torch.float16)
            padded[:, : embeds.shape[1]] = embeds
            embeds = padded
        out = session.run_named(
            {
                "inputs_embeds": embeds,
                "valid": torch.tensor([past], dtype=torch.int32),
                "current": torch.tensor([count], dtype=torch.int32),
            },
            outputs=("hidden", "logits"),
        )
        hidden = out["hidden"]
        logits = out["logits"]
        if hidden.ndim == 3 and hidden.shape[1] > 1:
            idx = min(count, hidden.shape[1]) - 1
            hidden = hidden[:, idx : idx + 1]
        if logits.ndim == 3 and logits.shape[1] > 1:
            idx = min(count, logits.shape[1]) - 1
            logits = logits[:, idx : idx + 1]
        return hidden, logits

    def generate(
        self,
        text: str,
        *,
        ref_audio: str | Path | None = None,
        guidance_scale: float | None = None,
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        rng = torch.Generator().manual_seed(int(seed))
        cfg_scale = 1.3 if guidance_scale is None else float(guidance_scale)
        embeds = self._build_prompt(text, ref_audio=ref_audio)
        prompt_len = int(embeds.shape[1])

        for name in self.lm_prefill.cache_names:
            self.lm_prefill.zero_input(name)
        for name in self.lm_neg.cache_names:
            self.lm_neg.zero_input(name)
        self._reset_streaming(self.acoustic_decoder)
        self._reset_streaming(self.speech_feedback)

        past = 0
        pos_hidden, logits = None, None
        while past < prompt_len:
            count = min(self.prefill_length, prompt_len - past)
            if past + self.prefill_length <= self.cache_capacity:
                pos_hidden, logits = self._run_lm(self.lm_prefill, embeds[:, past : past + count], past, count)
                past += count
            else:
                pos_hidden, logits = self._run_lm(self.lm_pos, embeds[:, past : past + 1], past, 1)
                past += 1

        speech_start_id = int(self.special["speech_start_id"])
        speech_end_id = int(self.special["speech_end_id"])
        speech_diff_id = int(self.special["speech_diffusion_id"])
        eos_id = int(self.special["eos_id"])

        neg_emb = self.token_embedding[speech_start_id].view(1, 1, -1)
        neg_past = 0
        dec_in = self.acoustic_decoder.logical_input_names[0]
        dec_out = self.acoustic_decoder.logical_output_names[0]
        fb_in_names = self.speech_feedback.logical_input_names
        fb_out = self.speech_feedback.logical_output_names[0]

        limit = min(self.cache_capacity - prompt_len, 512 if max_tokens is None else int(max_tokens))
        waves: list[torch.Tensor] = []

        for _ in range(max(1, limit)):
            assert logits is not None and pos_hidden is not None
            idx = int(torch.argmax(logits.reshape(-1)[: len(self.logit_token_ids)]).item())
            token = self.logit_token_ids[idx]
            if token == eos_id:
                break
            next_emb = self.token_embedding[token].view(1, 1, -1)
            if token == speech_end_id:
                self._reset_streaming(self.acoustic_decoder)
                self._reset_streaming(self.speech_feedback)
            elif token == speech_start_id:
                for name in self.lm_neg.cache_names:
                    self.lm_neg.zero_input(name)
                neg_past = 0
                neg_emb = next_emb
            elif token == speech_diff_id:
                neg_hidden, _ = self._run_lm(self.lm_neg, neg_emb, neg_past, 1)
                neg_past += 1
                condition = torch.cat([pos_hidden.reshape(1, -1), neg_hidden.reshape(1, -1)], dim=0)
                noise = torch.randn(self.diffusion.input_shape("noise"), generator=rng, dtype=torch.float32)
                guidance = torch.full(self.diffusion.input_shape("guidance_scale"), cfg_scale, dtype=torch.float32)
                speech = self.diffusion.run_named(
                    {"noise": noise, "condition": condition, "guidance_scale": guidance},
                    outputs=("output",),
                )["output"].float()
                latent = (speech / self.speech_scaling_factor - self.speech_bias_factor).reshape(1, 64, 1)
                wave = self.acoustic_decoder.run_named({dec_in: latent}, outputs=(dec_out,))[dec_out].float()
                waves.append(wave.reshape(-1))
                next_emb = self.speech_feedback.run_named(
                    {fb_in_names[0]: wave.reshape(1, 1, -1), fb_in_names[1]: speech.reshape(1, 1, 64).half()},
                    outputs=(fb_out,),
                )[fb_out].reshape(1, 1, -1).half()
                neg_emb = next_emb

            if past >= self.cache_capacity:
                break
            pos_hidden, logits = self._run_lm(self.lm_pos, next_emb, past, 1)
            past += 1

        waveform = torch.cat(waves, dim=0) if waves else torch.zeros(0, dtype=torch.float32)
        return waveform, self.sample_rate
