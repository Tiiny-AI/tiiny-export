"""MiniCPM-V 4.6 text and image runtime supporting dynamic SigLIP merger_4x + Craft LLM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoProcessor, PreTrainedTokenizerBase

from tiiny_example.common.logging import get_logger
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.session import (
    CraftSession,
    install_weight_packages,
    load_session,
    load_tcim,
)
from tiiny_example.common.vision import (
    build_dynamic_siglip_vision_inputs,
    is_dynamic_vision_config,
    patchify_siglip_tile,
    run_dynamic_vision,
)
from tiiny_example.llm.special_tokenizers.tokenizer_utils import build_tokenizer_from_dir


logger = get_logger(__name__)


class MiniCPMV4_6Model:
    """Run MiniCPM-V 4.6 prefill/decode graphs and single-bucket dynamic SigLIP ViT."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        load_start = time.perf_counter()
        tcim = load_tcim()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.image_token_id = int(config.get("image_token_id", 248056))
        self.image_token_num = int(config.get("image_token_num", 256))
        self.patch_size = int(config.get("vision_patch_size", 14))

        self.weight_manager = tcim.runtime.WeightManager(0) if weight_manager is None else weight_manager
        install_weight_packages(config, self.model_dir, self.weight_manager, tcim=tcim)

        prefill_path = self.model_dir / config["hmm_text_prefill_llm_path"]
        decode_path = self.model_dir / config["hmm_text_decode_llm_path"]
        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None

        self.prefill = load_session(prefill_path, self.weight_manager, ports_path=prefill_ports, tcim=tcim)
        self.prefill_length = int(self.prefill.get_input_shape(0)[1])
        self.decode = load_session(
            decode_path,
            self.weight_manager,
            ports_path=decode_ports,
            dummy_all_caches=isinstance(self.prefill, CraftSession),
            tcim=tcim,
        )
        if self.decode.get_input_shape(0)[1] != 1:
            raise ValueError("The decode graph must accept one token")
        if isinstance(self.prefill, CraftSession) and isinstance(self.decode, CraftSession):
            self.prefill.bind_shared_caches(self.decode)

        assets_dir = self.model_dir / config.get("hf_model_path", config.get("tokenizer_dir", "."))
        self.tokenizer = build_tokenizer_from_dir(assets_dir)
        self.embedding_weight = (
            load_file(str(self.model_dir / config["token_embedding_path"]))["weight"].to(torch.float16).contiguous()
        )
        self.hidden_size = int(self.embedding_weight.shape[-1])
        self.eos_ids = {getattr(self.tokenizer, "eos_token_id", None)} - {None}

        self.dynamic_vision_config = config.get("dynamic_vision") if is_dynamic_vision_config(config) else None
        self.vision = None
        if self.dynamic_vision_config is not None:
            dyn_ports = (
                self.model_dir / self.dynamic_vision_config["ports_path"]
                if self.dynamic_vision_config.get("ports_path")
                else None
            )
            self.vision = load_session(
                self.model_dir / self.dynamic_vision_config["hmm_vision_path"],
                self.weight_manager,
                ports_path=dyn_ports,
                tcim=tcim,
            )
        elif config.get("models"):
            self.vision = load_session(
                self.model_dir / config["models"][0]["hmm_vision_path"],
                self.weight_manager,
                tcim=tcim,
            )
        self.processor = (
            AutoProcessor.from_pretrained(assets_dir, trust_remote_code=True)
            if self.vision is not None and (assets_dir / "preprocessor_config.json").is_file()
            else None
        )
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
        )

    def reset_state(self) -> None:
        if isinstance(self.prefill, CraftSession):
            self.prefill.reset_caches()
            if isinstance(self.decode, CraftSession):
                self.prefill.bind_shared_caches(self.decode)

    @torch.inference_mode()
    def encode_vision_tile(
        self,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor,
        patch_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one SigLIP tile via single-bucket dynamic ViT (`merger_4x`) or legacy ONNX."""
        if self.vision is None:
            raise ValueError("This MiniCPM-V 4.6 package has no vision graph")
        if self.dynamic_vision_config is not None:
            pixels, pos = patchify_siglip_tile(
                pixel_values, position_ids, patch_attention_mask, patch_size=self.patch_size
            )
            dyn_inputs, active = build_dynamic_siglip_vision_inputs(
                pixels, pos, patch_capacity=int(self.dynamic_vision_config["patch_capacity"])
            )
            return run_dynamic_vision(self.vision, dyn_inputs, family="siglip_merger_4x", active_tokens=active)[
                "image_embeds"
            ]
        return self.vision.forward([pixel_values, position_ids, patch_attention_mask])[0].reshape(-1, self.hidden_size)

    def preprocess_prompt(self, prompt: str) -> torch.Tensor:
        kwargs = {"enable_thinking": False} if isinstance(self.tokenizer, PreTrainedTokenizerBase) else {}
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **kwargs,
        )
        return encoded["input_ids"]

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        max_new_tokens: int = 128,
        *,
        inputs_embeds: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        if (prompt is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of prompt or inputs_embeds")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be positive")

        total_start = time.perf_counter()
        prompt_ids: torch.Tensor | None = None
        if inputs_embeds is None:
            prompt_ids = self.preprocess_prompt(prompt)
            embeddings = F.embedding(prompt_ids, self.embedding_weight)
        else:
            embeddings = inputs_embeds.to(torch.float16)

        input_length = int(embeddings.shape[1])
        if not 0 < input_length < self.context_length:
            raise ValueError(f"Prompt must contain 1 to {self.context_length - 1} tokens")
        max_new_tokens = min(max_new_tokens, self.context_length - input_length)

        sampler: Sampler | None = None
        if temperature > 0.0 or repetition_penalty != 1.0:
            sampler = Sampler(
                temperature=1.0 if temperature == 0.0 else temperature,
                top_k=0 if temperature == 0.0 else top_k,
                top_p=1.0 if temperature == 0.0 else top_p,
                repetition_penalty=repetition_penalty,
            )

        self.reset_state()
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            padded = F.pad(chunk, (0, 0, 0, pad))
            pos_ids = torch.arange(past_length, past_length + self.prefill_length, dtype=torch.int32)
            linear_mask = np.zeros((1, self.prefill_length), dtype=np.float16)
            linear_mask[:, :current_length] = 1
            logits = self.prefill.forward(
                [
                    padded,
                    pos_ids,
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    linear_mask,
                ]
            )[0]
        prefill_seconds = time.perf_counter() - start

        generated: list[int] = []
        start = time.perf_counter()
        for step in range(max_new_tokens):
            step_logits = logits.reshape(-1, logits.shape[-1])[-1]
            token_id = int(step_logits.argmax().item() if sampler is None else sampler(step_logits, prompt_ids).item())
            if token_id in self.eos_ids:
                break
            generated.append(token_id)
            if len(generated) == max_new_tokens:
                break
            past_length = input_length + step
            token_embed = F.embedding(torch.tensor([[token_id]]), self.embedding_weight).to(torch.float16)
            logits = self.decode.forward(
                [
                    token_embed,
                    torch.tensor([past_length], dtype=torch.int32),
                    np.array([past_length], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                    np.ones((1, 1), dtype=np.float16),
                ]
            )[0]
        decode_seconds = time.perf_counter() - start
        total_seconds = time.perf_counter() - total_start
        generated_tokens = len(generated)

        return self.tokenizer.decode(generated, skip_special_tokens=True), {
            "prompt_tokens": input_length,
            "generated_tokens": generated_tokens,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": generated_tokens / decode_seconds if decode_seconds > 0 else 0.0,
            "total_seconds": total_seconds,
        }


MiniCPMV4_6 = MiniCPMV4_6Model
