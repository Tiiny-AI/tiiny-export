"""Qwen3-TTS runtime demo for tiiny_export Craft packages."""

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
from tiiny_example.common.sampler import Sampler
from tiiny_example.tts.common.audio import load_wav


class Qwen3TTSModel(SessionOwner):
    """Qwen3-TTS (talker + merged codec_predictor + streaming tokenizer decoder on NPU)."""

    def __init__(self, model_dir: str | Path, *, weight_manager=None) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config.get("speech_tokenizer_output_sample_rate", 24000))
        self.prefill_length = int(self.config["prefill_length"])
        self.context_length = int(self.config["context_length"])
        self.streaming_cfg = self.config["speech_tokenizer_decoder_streaming"]
        self.num_code_groups = 16

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir / self.config["hf_tokenizer_dir"]), local_files_only=True
        )
        with safe_open(str(self.model_dir / self.config["proj_embedding_path"]), framework="pt", device="cpu") as f:
            self.proj_embedding = f.get_tensor("weight").half()
        with safe_open(str(self.model_dir / self.config["codec_embedding_path"]), framework="pt", device="cpu") as f:
            self.codec_embedding = f.get_tensor("weight").half()
        with safe_open(
            str(self.model_dir / self.config["codec_predictor_embedding_path"]), framework="pt", device="cpu"
        ) as f:
            self.pred_embeddings = [f.get_tensor(f"{i}.weight").half() for i in range(self.num_code_groups - 1)]
        with safe_open(
            str(self.model_dir / self.config["speech_tokenizer_first_embedding_path"]), framework="pt", device="cpu"
        ) as f:
            self.speech_first_emb = f.get_tensor("first_0.weight").half()
        with safe_open(
            str(self.model_dir / self.config["speech_tokenizer_rest_embedding_path"]), framework="pt", device="cpu"
        ) as f:
            self.speech_rest_embs = [f.get_tensor(f"rest_{i}.weight").half() for i in range(self.num_code_groups - 1)]

        self._speaker_encoder_onnx = (
            self.model_dir / self.config["speaker_encoder_onnx_path"]
            if self.config.get("speaker_encoder_onnx_path")
            else None
        )
        self._speaker_encoder = None

        with self.loading_sessions(weight_manager):
            install_weight_packages(self.config, self.model_dir, self.weight_manager)
            self.talker_prefill = self.open_session(self.model_dir / self.config["prefill_hmm_path"])
            self.talker_decode = self.open_session(
                self.model_dir / self.config["decode_hmm_path"], dummy_all_caches=True
            )
            self.talker_prefill.bind_shared_caches(self.talker_decode)

            self.codec_predictor = self.open_session(self.model_dir / self.config["codec_predictor_merged_hmm_path"])
            self.speech_decoder = self.open_session(
                self.model_dir / self.config["speech_tokenizer_decoders"][0]["decoder_hmm_path"]
            )
            self.speech_post = self.open_session(
                self.model_dir / self.config["speech_tokenizer_decoder_postprocessors"][0]["decoder_hmm_path"]
            )

    def _extract_speaker_embedding(self, ref_audio: str | Path) -> torch.Tensor:
        if self._speaker_encoder_onnx is None:
            raise ValueError("This Qwen3-TTS package does not include a voice-clone speaker encoder")
        if self._speaker_encoder is None:
            from tiiny_example.common.onnx_session import create_optimized_session

            self._speaker_encoder = create_optimized_session(str(self._speaker_encoder_onnx))
        wav, _ = load_wav(ref_audio, target_sample_rate=int(self.config.get("speaker_encoder_sample_rate", 24000)))
        out = self._speaker_encoder.run(None, {"input_signal": wav.numpy().astype(np.float32)})[0]
        return torch.from_numpy(out).reshape(-1).half()

    def _codec_prefill_ids(self, language: str, speaker: str) -> list[int]:
        cfg = self.config
        lang = (language or "auto").strip().lower()
        aliases = {"zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean"}
        lang = aliases.get(lang, lang)
        if lang == "auto":
            return [cfg["codec_nothink_id"], cfg["codec_think_bos_id"], cfg["codec_think_eos_id"]]
        lang_ids = cfg["codec_language_id"]
        if lang not in lang_ids:
            raise ValueError(f"Unsupported language {language!r}; available={sorted(lang_ids)}")
        lang_id = lang_ids[lang]
        if lang == "chinese" and speaker:
            dialect = cfg.get("spk_is_dialect", {}).get(speaker)
            if isinstance(dialect, str) and dialect in lang_ids:
                lang_id = lang_ids[dialect]
        return [cfg["codec_think_id"], cfg["codec_think_bos_id"], lang_id, cfg["codec_think_eos_id"]]

    def _build_prompt(
        self,
        text: str,
        *,
        language: str = "auto",
        voice: str | None = None,
        instruct: str = "",
        ref_audio: str | Path | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        speaker = (voice or "").strip().lower()
        if not speaker and cfg.get("model_type") == "custom_voice":
            speaker = "vivian"

        text_ids = self.tokenizer.encode(
            f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        proj_text = self.proj_embedding[text_ids]
        tts_bos = self.proj_embedding[cfg["tts_bos_token_id"]]
        tts_eos = self.proj_embedding[cfg["tts_eos_token_id"]]
        tts_pad = self.proj_embedding[cfg["tts_pad_token_id"]]
        codec_bos = self.codec_embedding[cfg["codec_bos_id"]]
        codec_pad = self.codec_embedding[cfg["codec_pad_id"]]

        rows: list[torch.Tensor] = []
        if instruct and cfg.get("support_instruct"):
            inst_ids = self.tokenizer.encode(f"<|im_start|>user\n{instruct}<|im_end|>\n", add_special_tokens=False)
            rows.extend(self.proj_embedding[inst_ids])

        # Role header (<|im_start|>, assistant, \n)
        rows.extend(proj_text[:3])

        # Codec control prefix + speaker/x-vector
        codec_rows = [self.codec_embedding[cid] for cid in self._codec_prefill_ids(language, speaker)]
        if ref_audio is not None:
            codec_rows.append(self._extract_speaker_embedding(ref_audio))
        elif cfg.get("model_type") != "voice_design" and speaker:
            spk_ids = cfg["spk_id"]
            if speaker not in spk_ids:
                raise ValueError(f"Unsupported speaker {speaker!r}; available={sorted(spk_ids)}")
            codec_rows.append(self.codec_embedding[spk_ids[speaker]])
        codec_rows.extend([codec_pad, codec_bos])

        for i in range(len(codec_rows) - 1):
            text_side = tts_bos if i + 2 == len(codec_rows) else tts_pad
            rows.append(text_side + codec_rows[i])

        # Text body + EOS + codec BOS
        for i in range(3, len(text_ids) - 5):
            rows.append(proj_text[i] + codec_pad)
        rows.append(tts_eos + codec_pad)
        rows.append(tts_pad + codec_bos)
        return torch.stack(rows, dim=0).unsqueeze(0), tts_pad

    def _prefill_talker(self, prompt_embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for name in self.talker_prefill.cache_names:
            self.talker_prefill.zero_input(name)
        total = int(prompt_embeds.shape[1])
        hidden_out, logits_out = None, None
        for offset in range(0, total, self.prefill_length):
            cur = min(self.prefill_length, total - offset)
            chunk = torch.zeros((1, self.prefill_length, prompt_embeds.shape[2]), dtype=torch.float16)
            chunk[:, :cur] = prompt_embeds[:, offset : offset + cur]
            out = self.talker_prefill.run_named(
                {
                    "inputs_embeds": chunk,
                    "valid": torch.tensor([offset], dtype=torch.int32),
                    "current": torch.tensor([cur], dtype=torch.int32),
                },
                outputs=("hidden_states", "logits"),
            )
            hidden_out, logits_out = out["hidden_states"], out["logits"]
        assert hidden_out is not None and logits_out is not None
        return hidden_out, logits_out

    def _decode_speech(self, codes: list[list[int]]) -> torch.Tensor:
        if not codes:
            return torch.zeros(0, dtype=torch.float32)
        spec = self.streaming_cfg
        chunk_size = int(spec["chunk_size"])
        sliding_window = int(spec["sliding_window"])
        ratio = int(math.prod(spec["upsampling_ratios"]))
        wav_upsample = int(spec["waveform_upsample"])
        width = ((sliding_window + chunk_size - 1 + 15) // 16) * 16

        for name in self.speech_decoder.cache_names:
            self.speech_decoder.zero_input(name)
        for in_name, _ in self.speech_decoder.port_map.state_output_pairs:
            self.speech_decoder.model.zero_input(in_name)
        self.speech_decoder.reset_state()
        for in_name, _ in self.speech_post.port_map.state_output_pairs:
            self.speech_post.model.zero_input(in_name)
        self.speech_post.reset_state()

        dec_inputs = self.speech_decoder.logical_input_names
        code_embeds_port = dec_inputs[0]
        mask_port = dec_inputs[1]
        post_in_port = self.speech_post.logical_input_names[0]
        post_out_port = self.speech_post.logical_output_names[0]
        post_len = self.speech_post.input_shape(post_in_port)[2]
        hidden_dim = self.speech_first_emb.shape[1]

        chunks: list[torch.Tensor] = []
        history = torch.zeros((1, int(spec["latent_dim"]), 0), dtype=torch.float16)
        position = 0

        for offset in range(0, len(codes), chunk_size):
            count = min(chunk_size, len(codes) - offset)
            embedded = torch.zeros((self.num_code_groups, chunk_size, hidden_dim), dtype=torch.float16)
            for f_idx in range(count):
                frame = codes[offset + f_idx]
                embedded[0, f_idx] = self.speech_first_emb[frame[0]]
                for g in range(1, self.num_code_groups):
                    embedded[g, f_idx] = self.speech_rest_embs[g - 1][frame[g]]
            embedded = embedded.reshape(self.speech_decoder.input_shape(code_embeds_port))

            start = max(0, position - sliding_window + 1)
            q_pos = position + torch.arange(chunk_size)[:, None]
            k_pos = start + torch.arange(width)[None, :]
            valid_mask = (k_pos <= q_pos) & (k_pos > q_pos - sliding_window) & (k_pos < position + count)
            mask = torch.where(valid_mask, 0.0, -65504.0).view(1, 1, chunk_size, width)

            dec_out = self.speech_decoder.run_named(
                {
                    code_embeds_port: embedded,
                    mask_port: mask,
                    "valid": torch.tensor([position], dtype=torch.int32),
                    "current": torch.tensor([count], dtype=torch.int32),
                },
                outputs=("hidden_states",),
            )["hidden_states"]
            hidden = dec_out[:, :, : count * ratio].clone()

            if self.speech_post.port_map.state_output_pairs:
                post_in = torch.zeros((1, hidden.shape[1], post_len), dtype=torch.float16)
                post_in[:, :, : hidden.shape[2]] = hidden
                wave = self.speech_post.run_named({post_in_port: post_in}, outputs=(post_out_port,))[post_out_port]
                chunks.append(wave.reshape(-1)[: count * ratio * wav_upsample].float())
            else:
                overlap = int(history.shape[2])
                combined = torch.cat([history, hidden], dim=2)
                post_in = torch.zeros((1, combined.shape[1], post_len), dtype=torch.float16)
                post_in[:, :, : combined.shape[2]] = combined
                wave = self.speech_post.run_named({post_in_port: post_in}, outputs=(post_out_port,))[post_out_port]
                chunks.append(
                    wave.reshape(-1)[overlap * wav_upsample : (overlap + count * ratio) * wav_upsample].float()
                )
                keep = int(spec["postprocessor_overlap"])
                history = combined[:, :, -keep:].clone() if keep > 0 else history
            position += count

        return torch.cat(chunks, dim=0)

    def generate(
        self,
        text: str,
        *,
        language: str = "auto",
        voice: str | None = None,
        instruct: str = "",
        ref_audio: str | Path | None = None,
        max_tokens: int | None = None,
        seed: int = 42,
    ) -> tuple[torch.Tensor, int]:
        talker_sampler = Sampler(temperature=0.9, top_k=50, top_p=0.95, repetition_penalty=1.05, seed=seed)
        codec_sampler = Sampler(temperature=0.9, top_k=50, top_p=1.0, seed=seed + 1)
        prompt_embeds, tts_pad = self._build_prompt(
            text, language=language, voice=voice, instruct=instruct, ref_audio=ref_audio
        )
        hidden, logits = self._prefill_talker(prompt_embeds)
        valid_len = int(prompt_embeds.shape[1])
        eos_id = int(self.config["codec_eos_token_id"])
        limit = min(self.context_length - valid_len - 1, 512 if max_tokens is None else int(max_tokens))

        codes: list[list[int]] = []
        for _ in range(max(1, limit)):
            token_id = int(talker_sampler(logits).item())
            if token_id == eos_id:
                break

            code0_emb = self.codec_embedding[token_id].view(1, 1, -1)
            pred_in = torch.cat([hidden.reshape(1, 1, -1).half(), code0_emb], dim=1)
            pred_out = self.codec_predictor.run_named(
                {"inputs_embeds": pred_in}, outputs=("logits", "codec_ids", "codec_sum")
            )
            rest_ids = pred_out["codec_ids"].reshape(-1).tolist()
            final_id = int(codec_sampler(pred_out["logits"]).item())
            rest_ids.append(final_id)
            codes.append([token_id, *rest_ids])

            frame_sum = pred_out["codec_sum"].reshape(1, 1, -1).half() + self.pred_embeddings[-1][final_id].view(
                1, 1, -1
            )
            next_in = frame_sum + tts_pad.view(1, 1, -1)
            out = self.talker_decode.run_named(
                {
                    "inputs_embeds": next_in,
                    "valid": torch.tensor([valid_len], dtype=torch.int32),
                    "current": torch.tensor([1], dtype=torch.int32),
                },
                outputs=("hidden_states", "logits"),
            )
            hidden, logits = out["hidden_states"], out["logits"]
            valid_len += 1

        waveform = self._decode_speech(codes)
        return waveform, self.sample_rate
