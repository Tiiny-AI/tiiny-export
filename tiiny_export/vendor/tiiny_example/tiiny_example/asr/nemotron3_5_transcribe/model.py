"""Craft-native runtime wrapper for Nemotron-3.5-Transcribe-30B-A4B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiiny_example.asr.common.audio import load_wav
from tiiny_example.common.onnx_session import create_optimized_session
from tiiny_example.common.runtime.craft import load_session
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages, installed_weights
from tiiny_example.common.sampler import Sampler


_DEFAULT_PROMPT = (
    "Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. "
    "Formatting: punctuation and capitalization. Output: transcript only."
)


def _resolve_asset(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def _normalize_mel(mel: torch.Tensor) -> torch.Tensor:
    x = mel.float()
    mean = x[..., :1] + (x - x[..., :1]).mean(-1, keepdim=True)
    std = ((x - mean).square().sum(-1, keepdim=True) / max(int(x.shape[-1]) - 1, 1)).sqrt()
    return (x - mean) / (std + 1e-5)


class NemotronTranscribeModel(SessionOwner):
    """Run Nemotron-3.5-Transcribe audio encoders, fusion, diar head, and hybrid Mamba-MoE LLM."""

    def __init__(self, model_dir: str | Path, *, weight_manager: Any | None = None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tok_dir = _resolve_asset(self.model_dir, self.config.get("tokenizer_dir") or ".")
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        proc_cfg_path = tok_dir / "processor_config.json"
        if proc_cfg_path.is_file():
            proc_cfg = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
            self.default_prompt = str(proc_cfg.get("default_transcription_prompt") or _DEFAULT_PROMPT)
        else:
            self.default_prompt = _DEFAULT_PROMPT

        self.embeddings = load_file(
            str(_resolve_asset(self.model_dir, self.config["embedding_path"]))
        )["weight"].to(torch.float16)
        self.audio_weights = load_file(str(_resolve_asset(self.model_dir, self.config["audio_runtime_path"])))
        meta = self.config["metadata"]
        self.pattern = str(meta["pattern"])
        self.hidden_size = int(meta["hidden_size"])
        self.vocab_size = int(meta["vocab_size"])
        self.audio_token_id = int(meta["audio_token_id"])
        self.eos_ids = {int(t) for t in meta["eos_token_ids"]}
        self.spk_threshold = float(meta.get("speaker_activity_threshold", 0.5))
        self.context_length = int(self.config["context_length"])

        self.graphs: dict[str, dict[str, str]] = self.config["graphs"]
        self.manifests: dict[str, str] = dict(self.config.get("weight_manifests") or {})
        self.diar_head = create_optimized_session(
            str(_resolve_asset(self.model_dir, self.graphs["diar_head"]["dynamic"]))
        )

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager, components=("llm",))
            llm_buckets = {int(k): p for k, p in self.graphs["llm"].items()}
            self.prefill_length = max(k for k in llm_buckets if k != 2)
            self.prefill = self.open_session(self.model_dir / llm_buckets[self.prefill_length])
            self.verify = self.open_session(self.model_dir / llm_buckets[2], dummy_all_caches=True)
            cache_names = [phys for _, phys, _ in self.prefill.port_map.cache_ports]
            self.prefill.share_caches(self.verify, cache_names)

        self._mamba_indices = [i for i, ch in enumerate(self.pattern) if ch == "M"]

    def _rotate_prefill_conv_states(self) -> None:
        for m_idx in self._mamba_indices:
            state_name = f"conv_state_{m_idx}"
            out_name = f"conv_out_{m_idx}"
            prev_buf = self.prefill.model.get_dev_input(state_name)
            next_buf = self.prefill.model.get_dev_output(out_name)
            self.prefill.model.set_dev_input(state_name, next_buf)
            self.prefill.model.set_dev_output(out_name, prev_buf)
            self.verify.model.set_dev_input(state_name, next_buf)

    def _rotate_verify_mamba_states(self, count: int) -> None:
        for m_idx in self._mamba_indices:
            for prefix in ("conv", "ssm"):
                state_name = f"{prefix}_state_{m_idx}"
                out_name = f"{prefix}_{count}_{m_idx}"
                prev_buf = self.verify.model.get_dev_input(state_name)
                next_buf = self.verify.model.get_dev_output(out_name)
                self.verify.model.set_dev_input(state_name, next_buf)
                self.verify.model.set_dev_output(out_name, prev_buf)
                self.prefill.model.set_dev_input(state_name, next_buf)

    def _run_audio_stage(
        self,
        component: str,
        bucket: int,
        inputs: dict[str, torch.Tensor],
        output_name: str,
    ) -> torch.Tensor:
        hmm_path = self.model_dir / self.graphs[component][str(bucket)]
        manifest = self.manifests.get(component)
        if manifest:
            manifest_path = _resolve_asset(self.model_dir, manifest)
            with installed_weights(manifest_path, self.weight_manager):
                with load_session(hmm_path, self.weight_manager) as sess:
                    return sess.forward(inputs, outputs=[output_name])[0]
        with load_session(hmm_path, self.weight_manager) as sess:
            return sess.forward(inputs, outputs=[output_name])[0]

    def _extract_mel(self, waveform: torch.Tensor) -> tuple[torch.Tensor, int]:
        x = waveform.float().reshape(-1)
        x = torch.cat((x[:1], x[1:] - 0.97 * x[:-1]))
        spec = (
            torch.stft(
                x,
                512,
                160,
                400,
                window=self.audio_weights["window"],
                center=True,
                pad_mode="constant",
                return_complex=True,
            )
            .abs()
            .square()
        )
        features = torch.log(self.audio_weights["mel_filters"] @ spec + 2**-24)
        if features.ndim == 2:
            features = features.unsqueeze(0)
        valid_frames = max(1, int(waveform.numel()) // 160)
        return features[..., :valid_frames], valid_frames

    def _encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        mel, valid_frames = self._extract_mel(waveform)
        diar_buckets = sorted(int(k) for k in self.graphs["diar_encoder"])
        asr_len = next((b for b in diar_buckets if valid_frames <= b * 8), diar_buckets[-1])

        mel_bucket = asr_len * 8
        used_mel = min(valid_frames, mel_bucket)
        valid_enc = (used_mel + 7) // 8
        mask = torch.zeros((1, 1, 1, asr_len), dtype=torch.float16)
        mask[..., valid_enc:] = -65504.0

        asr_x = _normalize_mel(mel[..., :used_mel])
        asr_x = F.pad(asr_x, (0, mel_bucket - used_mel))
        asr_stacked = asr_x.transpose(1, 2).reshape(1, asr_len, 1024).half()
        asr_feats = self._run_audio_stage(
            "asr_encoder",
            asr_len,
            {"stacked_mel": asr_stacked, "attention_mask": mask},
            "encoder_features",
        )

        diar_x = F.pad(mel[..., :used_mel].float(), (0, mel_bucket - used_mel))
        diar_stacked = diar_x.transpose(1, 2).reshape(1, asr_len, 1024).half()
        diar_feats = self._run_audio_stage(
            "diar_encoder",
            asr_len,
            {"stacked_mel": diar_stacked, "attention_mask": mask},
            "encoder_features",
        )

        probs_np = self.diar_head.run(
            None,
            {"encoder_features": diar_feats[:, :valid_enc].float().contiguous().numpy()},
        )[0]
        spk = (torch.from_numpy(probs_np) > self.spk_threshold).float()
        spk = F.layer_norm(
            spk,
            (8,),
            self.audio_weights["diar_norm.weight"],
            self.audio_weights["diar_norm.bias"],
            1e-5,
        )
        infusion = spk @ self.audio_weights["speaker_kernel"]
        infusion = F.pad(infusion, (0, 0, 0, asr_len - valid_enc)).half()

        fused = self._run_audio_stage(
            "fusion",
            asr_len,
            {"asr_features": asr_feats, "speaker_embedding": infusion},
            "audio_embeddings",
        )
        return fused[:, :valid_enc, :]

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
        waveform, sr = load_wav(audio_path, target_sample_rate=16000)
        audio_seconds = float(waveform.numel()) / float(sr)
        audio_embeds = self._encode_audio(waveform)
        num_audio = int(audio_embeds.shape[1])

        templated = (
            f"<|im_start|>system\n<|im_end|>\n"
            f"<|im_start|>user\n{prompt.strip() or self.default_prompt} <|audio|><|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )
        prompt_ids = self.tokenizer.encode(templated, add_special_tokens=False)
        audio_pos = prompt_ids.index(self.audio_token_id)
        before_ids = prompt_ids[:audio_pos]
        after_ids = prompt_ids[audio_pos + 1 :]
        total = len(before_ids) + num_audio + len(after_ids)
        if total >= self.context_length:
            raise ValueError(f"Prompt length {total} exceeds context_length {self.context_length}")

        before_emb = self.embeddings[torch.tensor(before_ids, dtype=torch.long)].unsqueeze(0)
        after_emb = self.embeddings[torch.tensor(after_ids, dtype=torch.long)].unsqueeze(0)
        prompt_embeds = torch.cat([before_emb, audio_embeds.to(before_emb.dtype), after_emb], dim=1)

        self.prefill.reset_caches()
        past_len = 0
        mtp_len = 0
        last_logits = None
        last_hidden = None

        chunk_buf = torch.zeros((1, self.prefill_length, self.hidden_size), dtype=torch.float16)
        linear_mask = torch.zeros((1, 1, self.prefill_length), dtype=torch.float16)
        teacher_buf = torch.zeros((1, self.prefill_length, self.hidden_size), dtype=torch.float16)
        prefill_outputs = ("logits", "hidden_out")

        for start in range(0, total, self.prefill_length):
            end = min(start + self.prefill_length, total)
            cur = end - start
            chunk_buf.zero_()
            chunk_buf[:, :cur, :] = prompt_embeds[:, start:end, :]
            linear_mask.zero_()
            linear_mask[..., :cur] = 1.0
            teacher_buf.zero_()
            if cur > 1:
                teacher_buf[:, : cur - 1, :] = prompt_embeds[:, start + 1 : end, :]
            mtp_cur = cur - 1
            if end < total:
                teacher_buf[:, cur - 1 : cur, :] = prompt_embeds[:, end : end + 1, :]
                mtp_cur = cur

            out = self.prefill.run_named(
                {
                    "inputs_embeds": chunk_buf,
                    "past_seq_length": torch.tensor([past_len], dtype=torch.int32),
                    "current_input_length": torch.tensor([cur], dtype=torch.int32),
                    "linear_mask": linear_mask,
                    "teacher_embeddings": teacher_buf,
                    "mtp_current_input_length": torch.tensor([mtp_cur], dtype=torch.int32),
                },
                outputs=prefill_outputs,
            )
            self._rotate_prefill_conv_states()
            last_logits = out["logits"]
            last_hidden = out["hidden_out"]
            past_len += cur
            mtp_len += mtp_cur

        sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)
        generated: list[int] = []
        next_tok = int(sampler(last_logits).item())
        prev_hidden = last_hidden.view(1, 1, self.hidden_size)
        pending_tok: int | None = None
        pending_hidden: torch.Tensor | None = None

        verify_outputs = ("logits", "draft_id", "hidden_1", "hidden_2")

        while len(generated) < max_tokens and past_len < self.context_length:
            if next_tok in self.eos_ids:
                break
            generated.append(next_tok)
            if len(generated) >= max_tokens or past_len >= self.context_length:
                break

            allow_two = self._is_greedy(temperature, top_k, top_p) and (past_len + 2 <= self.context_length)
            tok_embed = self.embeddings[next_tok].view(1, 1, self.hidden_size)

            mtp_embeds = torch.zeros((1, 2, self.hidden_size), dtype=torch.float16)
            mtp_prev = torch.zeros((1, 2, self.hidden_size), dtype=torch.float16)
            if pending_tok is not None and pending_hidden is not None:
                mtp_embeds[:, 0:1, :] = self.embeddings[pending_tok].view(1, 1, self.hidden_size)
                mtp_prev[:, 0:1, :] = pending_hidden
                mtp_embeds[:, 1:2, :] = tok_embed
                mtp_prev[:, 1:2, :] = prev_hidden
                mtp_inputs = 2
            else:
                mtp_embeds[:, 0:1, :] = tok_embed
                mtp_prev[:, 0:1, :] = prev_hidden
                mtp_inputs = 1

            out = self.verify.run_named(
                {
                    "inputs_embeds": tok_embed,
                    "past_seq_length": torch.tensor([past_len], dtype=torch.int32),
                    "current_input_length": torch.tensor([2 if allow_two else 1], dtype=torch.int32),
                    "mtp_inputs_embeds": mtp_embeds,
                    "previous_hidden": mtp_prev,
                    "mtp_past_length": torch.tensor([mtp_len], dtype=torch.int32),
                    "mtp_current_input_length": torch.tensor([mtp_inputs], dtype=torch.int32),
                },
                outputs=verify_outputs,
            )

            draft_id = int(out["draft_id"].reshape(-1)[0].item())
            v_logits = out["logits"].reshape(2, self.vocab_size)
            accepted = allow_two and (draft_id == int(torch.argmax(v_logits[0]).item()))
            count = 2 if accepted else 1

            self._rotate_verify_mamba_states(count)

            past_len += count
            mtp_len += mtp_inputs
            if accepted:
                if draft_id in self.eos_ids:
                    break
                generated.append(draft_id)
                pending_tok = draft_id
                pending_hidden = out["hidden_1"].view(1, 1, self.hidden_size)
                prev_hidden = out["hidden_2"].view(1, 1, self.hidden_size)
                next_tok = int(torch.argmax(v_logits[1]).item())
            else:
                pending_tok = None
                pending_hidden = None
                prev_hidden = out["hidden_1"].view(1, 1, self.hidden_size)
                next_tok = int(sampler(v_logits[0:1]).item())

        text = self.tokenizer.decode(generated, skip_special_tokens=True).replace("\x00", "").strip()
        return text, audio_seconds

    @staticmethod
    def _is_greedy(temperature: float, top_k: int, top_p: float) -> bool:
        return temperature == 0.0 or (temperature == 1.0 and top_k == 0 and top_p >= 1.0)
