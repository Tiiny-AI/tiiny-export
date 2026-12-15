"""VoxCPM2 TTS runtime demo for tiiny_export Craft packages."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages


class VoxCPM2Model(SessionOwner):
    """VoxCPM2 (Base LM + Residual LM + FSQ readout + Local Encoder + 10-step DiT + AudioVAE)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(self.config["context_length"])
        self.prefill_length = int(self.config["prefill_length"])

        tok_dir = self.model_dir / self.config["tokenizer_dir"]
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tok_dir / "tokenizer.json"))
        model_cfg = json.loads((tok_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size = int(model_cfg.get("patch_size", 4))
        self.feat_dim = int(model_cfg.get("feat_dim", 64))
        self.scale_emb = float(model_cfg.get("lm_config", {}).get("scale_emb", 1.0))
        self.fsq_scale = int(model_cfg.get("scalar_quantization_scale", 9))
        self.sample_rate = int(model_cfg.get("audio_vae_config", {}).get("out_sample_rate", 48000))
        self.audio_start_id = int(model_cfg.get("audio_start_token", 101))

        with safe_open(str(self.model_dir / self.config["embedding_path"]), framework="pt", device="cpu") as f:
            self.token_embedding = f.get_tensor("weight").float()
        with safe_open(
            str(self.model_dir / self.config["residual_lm"]["readout_path"]), framework="pt", device="cpu"
        ) as f:
            self.fsq_project_table = f.get_tensor("project_table").float()
            self.fsq_project_bias = f.get_tensor("project_bias").float()
            self.fsq_eos_table = f.get_tensor("eos_table").float()
            self.fsq_eos_bias = f.get_tensor("eos_bias").float()
            self.stop_weight = f.get_tensor("stop_weight").float()
            self.stop_bias = f.get_tensor("stop_bias").float()
            self.stop_head_weight = f.get_tensor("stop_head_weight").float()

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.base_prefill = self.open_session(self.model_dir / self.config["base_lm"]["prefill_path"])
            self.base_decode = self.open_session(
                self.model_dir / self.config["base_lm"]["decode_path"], dummy_all_caches=True
            )
            self.base_prefill.bind_shared_caches(self.base_decode)

            self.res_prefill = self.open_session(self.model_dir / self.config["residual_lm"]["prefill_path"])
            self.res_decode = self.open_session(
                self.model_dir / self.config["residual_lm"]["decode_path"], dummy_all_caches=True
            )
            self.res_prefill.bind_shared_caches(self.res_decode)

            self.feat_encoders = {
                int(k): self.open_session(self.model_dir / v)
                for k, v in self.config["feat_encoder"]["bucket_paths"].items()
            }
            self.dit = self.open_session(self.model_dir / self.config["dit"]["path"])
            self.vae_decoder = self.open_session(self.model_dir / self.config["audio_vae"]["decoder_path"])

    def _fsq_quantize_codes(self, fsq_hidden: torch.Tensor) -> torch.Tensor:
        levels = 2 * self.fsq_scale + 1
        quantized = torch.round(torch.tanh(fsq_hidden.float()) * self.fsq_scale).to(torch.int64) + self.fsq_scale
        dim = quantized.shape[-1]
        offsets = torch.arange(dim, dtype=torch.int64) * levels
        return quantized + offsets

    def _fsq_project(self, fsq_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self._fsq_quantize_codes(fsq_hidden.reshape(1, -1))
        projected = self.fsq_project_table[codes].sum(dim=1) + self.fsq_project_bias
        eos_h = torch.nn.functional.silu(self.fsq_eos_table[codes].sum(dim=1) + self.fsq_eos_bias)
        eos_logits = eos_h @ self.stop_head_weight.T
        return projected.view(1, 1, -1), eos_logits.reshape(-1)

    def _text_eos(self, hidden: torch.Tensor) -> torch.Tensor:
        eos_h = torch.nn.functional.silu(hidden.reshape(1, -1).float() @ self.stop_weight.T + self.stop_bias)
        return (eos_h @ self.stop_head_weight.T).reshape(-1)

    def _encode_patch(self, patch: torch.Tensor) -> torch.Tensor:
        """Encode one [1, 1, patch_size, feat_dim] patch through the smallest feat_encoder bucket."""
        bucket = min(self.feat_encoders)
        session = self.feat_encoders[bucket]
        in_name = session.logical_input_names[0]
        out_name = session.logical_output_names[0]
        padded = torch.zeros((1, bucket, self.patch_size, self.feat_dim), dtype=torch.float16)
        padded[:, 0] = patch.half()
        return session.run_named({in_name: padded}, outputs=(out_name,))[out_name][:, :1].float()

    def _decode_vae_chunk(self, latents: torch.Tensor) -> torch.Tensor:
        in_name = self.vae_decoder.logical_input_names[0]
        out_name = self.vae_decoder.logical_output_names[0]
        chunk_frames = self.vae_decoder.input_shape(in_name)[2]
        valid = int(latents.shape[2])
        padded = torch.zeros((1, self.feat_dim, chunk_frames), dtype=torch.float16)
        padded[:, :, :valid] = latents.half()
        wave = self.vae_decoder.run_named({in_name: padded}, outputs=(out_name,))[out_name].float().reshape(-1)
        samples_per_frame = wave.numel() // chunk_frames
        return wave[: valid * samples_per_frame]

    def generate(
        self,
        text: str,
        *,
        guidance_scale: float | None = None,
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        rng = torch.Generator().manual_seed(int(seed))
        cfg_val = 2.0 if guidance_scale is None else float(guidance_scale)
        token_ids = self.tokenizer.encode(text, add_special_tokens=False) + [self.audio_start_id]
        prompt_len = len(token_ids)
        hidden_dim = self.token_embedding.shape[1]
        combined = (self.token_embedding[token_ids] * self.scale_emb).unsqueeze(0)

        for sess in (self.base_prefill, self.res_prefill):
            for name in sess.cache_names:
                sess.zero_input(name)
        for in_name, _ in self.vae_decoder.port_map.state_output_pairs:
            self.vae_decoder.model.zero_input(in_name)
        self.vae_decoder.reset_state()

        lm_hidden = None
        res_hidden = None
        for offset in range(0, prompt_len, self.prefill_length):
            count = min(self.prefill_length, prompt_len - offset)
            chunk = torch.zeros((1, self.prefill_length, hidden_dim), dtype=torch.float16)
            chunk[:, :count] = combined[:, offset : offset + count].half()
            base_out = self.base_prefill.run_named(
                {
                    "inputs_embeds": chunk,
                    "valid": torch.tensor([offset], dtype=torch.int32),
                    "current": torch.tensor([count], dtype=torch.int32),
                },
                outputs=("raw_hidden_states", "base_fsq_hidden"),
            )
            raw_h = base_out["raw_hidden_states"]
            zero_feat = torch.zeros_like(raw_h)
            res_out = self.res_prefill.run_named(
                {
                    "base_hidden_states": raw_h,
                    "residual_feat_embed": zero_feat,
                    "valid": torch.tensor([offset], dtype=torch.int32),
                    "current": torch.tensor([count], dtype=torch.int32),
                },
                outputs=("residual_hidden_states",),
            )
            if offset + count == prompt_len:
                lm_hidden = raw_h[:, count - 1 : count].float()
                res_hidden = res_out["residual_hidden_states"][:, count - 1 : count].float()

        assert lm_hidden is not None and res_hidden is not None
        eos_logits = self._text_eos(lm_hidden)
        cond = torch.zeros((1, self.feat_dim, self.patch_size), dtype=torch.float16)

        vae_chunk_frames = self.vae_decoder.input_shape(self.vae_decoder.logical_input_names[0])[2]

        max_patches = min(self.context_length - prompt_len, 256 if max_tokens is None else int(max_tokens))
        latent_buf: list[torch.Tensor] = []
        waves: list[torch.Tensor] = []
        past = prompt_len

        for step in range(max(1, max_patches)):
            noise = torch.randn((1, self.feat_dim, self.patch_size), generator=rng, dtype=torch.float32)
            dit_feed = {
                "x": noise.half(),
                "lm_hidden": lm_hidden.reshape(1, -1).half(),
                "residual_hidden": res_hidden.reshape(1, -1).half(),
                "cond": cond,
                "cfg_value": torch.full((1, 1, 1), cfg_val, dtype=torch.float16),
            }
            pred = self.dit.run_named(dit_feed, outputs=("pred_feat",))["pred_feat"].float()
            pred_patch = pred.reshape(1, self.patch_size, self.feat_dim)
            pred_cf = pred_patch.transpose(1, 2).contiguous()
            latent_buf.append(pred_cf)
            if sum(x.shape[2] for x in latent_buf) >= vae_chunk_frames:
                cat = torch.cat(latent_buf, dim=2)
                waves.append(self._decode_vae_chunk(cat[:, :, :vae_chunk_frames]))
                rem = cat[:, :, vae_chunk_frames:]
                latent_buf = [rem] if rem.shape[2] > 0 else []

            if step >= 2 and int(torch.argmax(eos_logits).item()) == 1:
                break
            if past >= self.context_length:
                break

            cond = pred_cf.half()
            feat_emb = self._encode_patch(pred_patch)
            base_out = self.base_decode.run_named(
                {
                    "inputs_embeds": feat_emb.half(),
                    "valid": torch.tensor([past], dtype=torch.int32),
                    "current": torch.tensor([1], dtype=torch.int32),
                },
                outputs=("base_fsq_hidden",),
            )
            lm_hidden, eos_logits = self._fsq_project(base_out["base_fsq_hidden"])
            res_out = self.res_decode.run_named(
                {
                    "base_hidden_states": lm_hidden.half(),
                    "residual_feat_embed": feat_emb.half(),
                    "valid": torch.tensor([past], dtype=torch.int32),
                    "current": torch.tensor([1], dtype=torch.int32),
                },
                outputs=("residual_hidden_states",),
            )
            res_hidden = res_out["residual_hidden_states"].float()
            past += 1

        if latent_buf:
            waves.append(self._decode_vae_chunk(torch.cat(latent_buf, dim=2)))
        waveform = torch.cat(waves, dim=0) if waves else torch.zeros(0, dtype=torch.float32)
        return waveform, self.sample_rate
