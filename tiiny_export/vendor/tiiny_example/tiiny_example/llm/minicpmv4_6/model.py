"""MiniCPM-V 4.6 text and image runtime supporting dynamic SigLIP merger_4x + Craft LLM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoProcessor, PreTrainedTokenizerBase

from tiiny_example.architectures.siglip import build_dynamic_siglip_vision_inputs, patchify_siglip_tile
from tiiny_example.common.dynamic_vision import is_dynamic_vision_config, run_dynamic_vision
from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens


logger = get_logger(__name__)


class MiniCPMV4_6Model(SessionOwner):
    """Run MiniCPM-V 4.6 prefill/decode graphs and single-bucket dynamic SigLIP ViT."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        load_start = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.image_token_id = int(config.get("image_token_id", 248056))
        self.image_token_num = int(config.get("image_token_num", 256))
        self.patch_size = int(config.get("vision_patch_size", 14))

        install_weight_packages(config, self.model_dir, self.weight_manager)

        self.prefill = self.open_session(
            self.model_dir / config["hmm_text_prefill_llm_path"],
            ports_path=self.model_dir / config["prefill_ports_path"],
        )
        self.decode = self.open_session(
            self.model_dir / config["hmm_text_decode_llm_path"],
            ports_path=self.model_dir / config["decode_ports_path"],
            dummy_all_caches=True,
        )
        self.prefill.bind_shared_caches(self.decode)
        self.prefill_length = self.prefill.input_shape("hidden")[1]
        if self.decode.input_shape("hidden")[1] != 1:
            raise ValueError("The decode graph must accept one token")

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
            self.vision = self.open_session(
                self.model_dir / self.dynamic_vision_config["hmm_vision_path"],
                ports_path=dyn_ports,
            )
        elif config.get("models"):
            self.vision = self.open_session(
                self.model_dir / config["models"][0]["hmm_vision_path"],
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
        self.prefill.reset_caches()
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
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if (prompt is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of prompt or inputs_embeds")
        generation = GenerationConfig(
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
        )

        total_start = time.perf_counter()
        prompt_ids: torch.Tensor | None = None
        if inputs_embeds is None:
            prompt_ids = self.preprocess_prompt(prompt)
            embeddings = F.embedding(prompt_ids, self.embedding_weight)
        else:
            embeddings = inputs_embeds.to(torch.float16)

        input_length = int(embeddings.shape[1])
        limit = generation.token_limit(input_length, self.context_length)
        sampler = generation.make_sampler()

        self.reset_state()
        # The recurrent branch multiplies by 1 for real tokens and 0 for padding.
        token_offsets = torch.arange(self.prefill_length)[None, :]
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            padded = F.pad(chunk, (0, 0, 0, pad))
            pos_ids = torch.arange(past_length, past_length + self.prefill_length, dtype=torch.int32)
            inputs = {
                "hidden": padded,
                "position_ids": pos_ids,
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "linear_mask": (token_offsets < current_length).half(),
            }
            logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        prefill_seconds = time.perf_counter() - start

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            token_embed = F.embedding(torch.tensor([[token_id]]), self.embedding_weight).to(torch.float16)
            inputs = {
                "hidden": token_embed,
                "position_ids": torch.tensor([past_length], dtype=torch.int32),
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "linear_mask": torch.ones((1, 1), dtype=torch.float16),
            }
            return self.decode.run_named(inputs, outputs=("logits",))["logits"]

        return generate_tokens(
            logits,
            decode_step,
            prompt_ids=prompt_ids,
            input_length=input_length,
            limit=limit,
            sampler=sampler,
            eos_ids=self.eos_ids,
            tokenizer=self.tokenizer,
            prefill_seconds=prefill_seconds,
            total_start=total_start,
        )


MiniCPMV4_6 = MiniCPMV4_6Model
