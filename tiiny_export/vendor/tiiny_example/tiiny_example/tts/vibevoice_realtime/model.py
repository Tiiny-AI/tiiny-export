"""VibeVoice-Realtime-0.5B streaming TTS runtime demo for tiiny_export Craft packages."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages


class VibeVoiceRealtimeModel(SessionOwner):
    """VibeVoice-Realtime-0.5B (windowed text/TTS LM + fused diffusion + streaming acoustic decoder)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        exec_cfg = self.config["execution"]
        self.capacity = int(exec_cfg["cache_capacity"])
        self.text_window = int(exec_cfg["text_window"])
        self.speech_window = int(exec_cfg["speech_window"])
        self.voices: dict[str, Path] = {k: self.model_dir / v for k, v in self.config["voices"].items()}
        self.default_voice = self.config["default_voice"]

        assets = self.config["assets"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / assets["tokenizer"]), local_files_only=True)
        with safe_open(str(self.model_dir / assets["embeddings"]), framework="pt", device="cpu") as f:
            self.embedding = f.get_tensor("weight").half()
            self.input_types = f.get_tensor("tts_input_types").float()
        norm = json.loads((self.model_dir / assets["latent_normalization"]).read_text(encoding="utf-8"))
        self.speech_scaling_factor = float(norm["speech_scaling_factor"])
        self.speech_bias_factor = float(norm["speech_bias_factor"])

        comps = self.config["components"]
        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.text_prefill = self.open_session(self.model_dir / comps["text_model"]["prefill_hmm"])
            self.text_decode = self.open_session(
                self.model_dir / comps["text_model"]["hmm"], dummy_all_caches=True
            )
            self.text_prefill.bind_shared_caches(self.text_decode)

            self.tts_prefill = self.open_session(self.model_dir / comps["tts_model"]["prefill_hmm"])
            self.tts_decode = self.open_session(self.model_dir / comps["tts_model"]["hmm"], dummy_all_caches=True)
            self.tts_prefill.bind_shared_caches(self.tts_decode)
            self.neg_decode = self.open_session(self.model_dir / comps["tts_model"]["hmm"])

            self.diffusion = self.open_session(self.model_dir / comps["diffusion_sampler"]["hmm"])
            self.connector = self.open_session(self.model_dir / comps["acoustic_connector"]["hmm"])
            self.decoder = self.open_session(self.model_dir / comps["acoustic_decoder"]["hmm"])

    def _restore_voice_caches(self, voice_path: Path) -> tuple[int, int, int, torch.Tensor]:
        def _restore_one(session, f, prefix: str) -> int:
            prefix_len = int(f.get_tensor(f"{prefix}.key_0").shape[2])
            for idx, phys_name in enumerate(session.cache_names):
                layer = idx // 2
                kind = "key" if idx % 2 == 0 else "value"
                tensor = f.get_tensor(f"{prefix}.{kind}_{layer}").view(torch.uint8)
                padded = torch.zeros(session.input_shape(phys_name), dtype=torch.uint8)
                padded[:, :, : tensor.shape[2], :] = tensor
                session.set_input(phys_name, padded)
            return prefix_len

        with safe_open(str(voice_path), framework="pt", device="cpu") as f:
            text_pos = _restore_one(self.text_prefill, f, "text")
            tts_pos = _restore_one(self.tts_prefill, f, "tts")
            neg_pos = _restore_one(self.neg_decode, f, "negative")
            neg_hidden = f.get_tensor("negative_hidden").clone()
        self.text_prefill.bind_shared_caches(self.text_decode)
        self.tts_prefill.bind_shared_caches(self.tts_decode)
        return text_pos, tts_pos, neg_pos, neg_hidden

    def _run_lm(self, session, embeds: torch.Tensor, past: int, count: int, *, outputs=("hidden",)):
        seq_len = session.input_shape("inputs_embeds")[1]
        if embeds.shape[1] < seq_len:
            padded = torch.zeros((1, seq_len, embeds.shape[2]), dtype=torch.float16)
            padded[:, : embeds.shape[1]] = embeds
            embeds = padded
        return session.run_named(
            {
                "inputs_embeds": embeds,
                "valid": torch.tensor([past], dtype=torch.int32),
                "current": torch.tensor([count], dtype=torch.int32),
            },
            outputs=outputs,
        )

    def generate(
        self,
        text: str,
        *,
        voice: str | None = None,
        guidance_scale: float | None = None,
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        voice_name = voice or self.default_voice
        if voice_name not in self.voices:
            raise ValueError(f"Unknown voice {voice_name!r}; available={sorted(self.voices)}")

        rng = torch.Generator().manual_seed(int(seed))
        cfg_scale = 1.5 if guidance_scale is None else float(guidance_scale)
        text_pos, tts_pos, neg_pos, neg_hidden = self._restore_voice_caches(self.voices[voice_name])

        for in_name, _ in self.decoder.port_map.state_output_pairs:
            self.decoder.model.zero_input(in_name)
        self.decoder.reset_state()

        token_ids = self.tokenizer.encode(text.strip() + "\n", add_special_tokens=False)
        conn_in = self.connector.logical_input_names[0]
        conn_out = self.connector.logical_output_names[0]
        dec_in = self.decoder.logical_input_names[0]
        dec_out = self.decoder.logical_output_names[0]

        speech_type = self.input_types[0].view(1, 1, -1)
        text_type = self.input_types[1].view(1, 1, -1)
        max_frames = 512 if max_tokens is None else int(max_tokens)

        waves: list[torch.Tensor] = []
        hidden = None
        cursor = 0
        finished = False

        while not finished and len(waves) < max_frames:
            if cursor < len(token_ids):
                chunk = token_ids[cursor : cursor + self.text_window]
                cursor += len(chunk)
                count = len(chunk)
                feats = self.embedding[chunk].unsqueeze(0)
                if text_pos + self.text_window <= self.capacity and tts_pos + self.text_window <= self.capacity:
                    enc = self._run_lm(self.text_prefill, feats, text_pos, count)["hidden"].float()
                    tts_in = (enc[:, :count] + text_type).half()
                    tts_h = self._run_lm(self.tts_prefill, tts_in, tts_pos, count)["hidden"]
                    last_idx = min(count, tts_h.shape[1]) - 1
                    hidden = tts_h[:, last_idx : last_idx + 1]
                else:
                    for i in range(count):
                        enc = self._run_lm(self.text_decode, feats[:, i : i + 1], text_pos + i, 1)["hidden"].float()
                        hidden = self._run_lm(self.tts_decode, (enc + text_type).half(), tts_pos + i, 1)["hidden"]
                text_pos += count
                tts_pos += count
                steps_this_window = self.speech_window if cursor < len(token_ids) else (max_frames - len(waves))
            else:
                steps_this_window = max_frames - len(waves)

            for _ in range(steps_this_window):
                if hidden is None or tts_pos >= self.capacity or neg_pos >= self.capacity or len(waves) >= max_frames:
                    finished = True
                    break
                condition = torch.cat([hidden.reshape(1, -1), neg_hidden.reshape(1, -1)], dim=0)
                noise = torch.randn(self.diffusion.input_shape("noise"), generator=rng, dtype=torch.float32)
                guidance = torch.full(self.diffusion.input_shape("guidance_scale"), cfg_scale, dtype=torch.float32)
                speech = self.diffusion.run_named(
                    {"noise": noise, "condition": condition, "guidance_scale": guidance},
                    outputs=("output",),
                )["output"].float()
                latent = (speech / self.speech_scaling_factor - self.speech_bias_factor).reshape(1, 64, 1)
                wave = self.decoder.run_named({dec_in: latent}, outputs=(dec_out,))[dec_out].float()
                waves.append(wave.reshape(-1))

                conn = self.connector.run_named({conn_in: speech.reshape(1, 1, 64).half()}, outputs=(conn_out,))[
                    conn_out
                ].float()
                feedback = (conn.reshape(1, 1, -1) + speech_type).half()
                pos_out = self._run_lm(self.tts_decode, feedback, tts_pos, 1, outputs=("hidden", "eos_logits"))
                neg_out = self._run_lm(self.neg_decode, feedback, neg_pos, 1, outputs=("hidden",))
                tts_pos += 1
                neg_pos += 1
                hidden = pos_out["hidden"]
                neg_hidden = neg_out["hidden"]
                eos_prob = float(torch.sigmoid(pos_out["eos_logits"].float().reshape(-1)[0]).item())
                if cursor >= len(token_ids) and eos_prob > 0.5:
                    finished = True
                    break

        waveform = torch.cat(waves, dim=0) if waves else torch.zeros(0, dtype=torch.float32)
        return waveform, self.sample_rate
