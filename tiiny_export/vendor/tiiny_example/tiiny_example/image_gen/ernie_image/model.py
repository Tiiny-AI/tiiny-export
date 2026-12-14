import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import frequency, key_mask, pad_tokens
from ..common.text import TextEncoder, load_embedding
from ..common.vae import TiledVAE


logger = get_logger(__name__)


class ErnieImageModel:
    """ERNIE-Image Turbo with NPU text conditioning and latent denoising."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.text_encoder = TextEncoder(
            AutoTokenizer.from_pretrained(root / cfg["tokenizer_dir"], local_files_only=True),
            load_embedding(root / cfg["token_embedding_path"]),
            Graph(root / cfg["text_encoder_hmm_path"], root / weights["text_encoder"]),
            cfg["max_text_tokens"],
            cached=True,
        )
        self.transformer_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer"]),
                dynamic_tokens=bool(b.get("dynamic_tokens", False)),
                token_order=tuple(b.get("token_order") or ()),
            )
            for b in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"])
        ]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae_scale_factor"],
        )
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched_cfg = json.loads((root / "scheduler/scheduler_config.json").read_text())
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg.get("schedule", sched_cfg))
        self.max_text_tokens = cfg["max_text_tokens"]
        self.timestep_dim = cfg["transformer"]["hidden_size"]
        self.latent_channels = self.transformer_buckets[0].graph.input_shapes[0][-1]
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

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
        positive = self.text_encoder.encode(prompt)
        negative = self.text_encoder.encode(negative_prompt) if guidance != 1 else None
        capacity = bucket.tokens
        text_capacity = self.max_text_tokens
        h, w = height // 16, width // 16
        count = h * w
        channels = self.latent_channels
        latents = torch.randn(1, count, channels, generator=torch.Generator().manual_seed(seed))
        scheduler = self.scheduler
        scheduler.set_timesteps(sigmas=torch.linspace(1, 0, steps + 1)[:-1].numpy())

        def predict(condition, t):
            length = condition.shape[1]
            if bucket.dynamic_tokens or bucket.token_order == ("text", "image"):
                positions = torch.zeros(1, text_capacity + capacity, 3, dtype=torch.int32)
                positions[0, :text_capacity, 0] = torch.arange(text_capacity)
                positions[0, text_capacity : text_capacity + count, 0] = length
                positions[0, text_capacity : text_capacity + count, 1] = torch.arange(h).repeat_interleave(w)
                positions[0, text_capacity : text_capacity + count, 2] = torch.arange(w).repeat(h)
                mask = torch.cat([key_mask(length, text_capacity), key_mask(count, capacity)], dim=-1)
            else:
                positions = torch.zeros(1, capacity + text_capacity, 3, dtype=torch.int32)
                positions[0, :count, 0] = length
                positions[0, :count, 1] = torch.arange(h).repeat_interleave(w)
                positions[0, :count, 2] = torch.arange(w).repeat(h)
                positions[0, capacity:, 0] = torch.arange(text_capacity)
                mask = torch.cat([key_mask(count, capacity), key_mask(length, text_capacity)], dim=-1)
            args = [
                pad_tokens(latents, capacity),
                pad_tokens(condition, text_capacity),
                frequency(t, self.timestep_dim, cosine_first=False),
                positions,
                mask,
            ]
            if bucket.dynamic_tokens:
                args.extend(
                    [
                        torch.tensor([text_capacity + count], dtype=torch.int32),
                        torch.tensor([count], dtype=torch.int32),
                    ]
                )
            return dit(*args)[0][:, :count]

        with bucket.graph as dit:
            for i, t in enumerate(scheduler.timesteps):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                latents = scheduler.step(pred, t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        image = self.vae.decode(latents.transpose(1, 2).reshape(1, channels, h, w))
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
