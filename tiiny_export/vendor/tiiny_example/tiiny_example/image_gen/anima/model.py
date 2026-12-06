import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import frequency, key_mask, pad_tokens, unpatchify
from ..common.text import load_embedding
from ..common.vae import TiledVAE
from .sampling import AnimaSampler


logger = get_logger(__name__)


class AnimaModel:
    """Anima with Qwen/T5 token conditioning and host Euler sampling."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.max_text_tokens = cfg["max_text_tokens"]
        self.t5_max_text_tokens = cfg["t5_max_text_tokens"]
        self.timestep_dim = cfg["timestep_embedding"]["embedding_dim"]
        self.qwen_tokenizer = AutoTokenizer.from_pretrained(root / cfg["tokenizer_qwen_dir"], local_files_only=True)
        self.t5_tokenizer = AutoTokenizer.from_pretrained(root / cfg["tokenizer_t5_dir"], local_files_only=True)
        self.embedding = load_embedding(root / cfg["token_embedding_path"]).half()
        self.t5_embedding = load_embedding(root / cfg["t5xxl_token_embedding_path"]).half()
        self.text_encoder = Graph(root / cfg["text_encoder_hmm_path"], root / weights["text_encoder"])
        self.text_chunk = self.text_encoder.input_shapes[0][1]
        self.transformer_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer"]),
                dynamic_tokens=bool(b.get("dynamic_tokens", False)),
            )
            for b in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"])
        ]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae_scale_factor"],
        )
        self.sampler = AnimaSampler(json.loads((root / "scheduler/scheduler_config.json").read_text()))
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

    def condition(self, prompt):
        qwen, t5 = self.qwen_tokenizer, self.t5_tokenizer
        ids = qwen(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_text_tokens,
        ).input_ids
        if not ids.numel():
            ids = torch.tensor([[qwen.pad_token_id or qwen.eos_token_id]])
        t5ids = t5(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        t5ids = torch.cat([t5ids, torch.tensor([[t5.eos_token_id]])], dim=1)[:, : self.t5_max_text_tokens]
        graph = self.text_encoder.load()
        try:
            embeds = pad_tokens(F.embedding(ids, self.embedding), self.text_chunk)
            t5embeds = pad_tokens(
                F.embedding(t5ids, self.t5_embedding),
                self.t5_max_text_tokens,
            )
            weights = torch.zeros(1, self.t5_max_text_tokens, 1)
            weights[:, : t5ids.shape[1]] = 1
            return graph(
                embeds,
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([ids.shape[1]], dtype=torch.int32),
                t5embeds,
                weights,
            )[0]
        finally:
            graph.close()

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        width=512,
        height=512,
        steps=None,
        guidance_scale=None,
        negative_prompt="",
        seed=42,
    ):
        started = time.perf_counter()
        steps = self.default_steps if steps is None else steps
        guidance = self.default_guidance_scale if guidance_scale is None else guidance_scale
        bucket = select_bucket(self.transformer_buckets, width // 16 * (height // 16))
        positive = self.condition(prompt)
        negative = self.condition(negative_prompt) if guidance != 1 else None
        dit = bucket.graph.load()
        h, w = height // 16, width // 16
        count = h * w
        generator = torch.Generator().manual_seed(seed)
        latents = torch.randn(1, 16, h * 2, w * 2, generator=generator)
        positions = torch.zeros(1, bucket.tokens, 3, dtype=torch.int32)
        positions[0, :count, 1] = torch.arange(h).repeat_interleave(w)
        positions[0, :count, 2] = torch.arange(w).repeat(h)
        mask = key_mask(count, bucket.tokens)
        sigmas = self.sampler.timesteps(steps)

        def predict(condition, t):
            image = F.pad(latents, (0, 0, 0, 0, 0, 1))
            # Cosmos patch input uses C/patch-H/patch-W; output uses patch-H/patch-W/C.
            tokens = image.reshape(1, 17, h, 2, w, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, count, 68)
            timestep = frequency(t, self.timestep_dim).unsqueeze(0)
            args = [
                pad_tokens(tokens, bucket.tokens),
                condition,
                timestep,
                positions,
                mask,
            ]
            if bucket.dynamic_tokens:
                args.append(torch.tensor([count], dtype=torch.int32))
            pred = dit(*args)[0]
            return unpatchify(pred.reshape(1, -1, 64)[:, :count], h * 2, w * 2, 16)

        try:
            for i, t in enumerate(sigmas[:-1]):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                latents = self.sampler.step(latents, pred, t, sigmas[i + 1], generator)
                logger.info("Denoise %d/%d", i + 1, steps)
        finally:
            dit.close()
        image = self.vae.decode(latents)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
