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


logger = get_logger(__name__)


class PromptEncoder:
    def __init__(self, root, config, tokenizer_dir, weights, *, pooled):
        self.tokenizer = AutoTokenizer.from_pretrained(root / tokenizer_dir, local_files_only=True)
        self.embedding = load_embedding(root / config["token_embedding_path"])
        self.graph = Graph(root / config["hmm_path"], root / weights)
        self.sequence_length = config["sequence_length"]
        self.hidden_size = config["hidden_size"]
        self.pooled = pooled

    def encode(self, prompt):
        ids = self.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=self.sequence_length,
            return_tensors="pt",
        ).input_ids
        with self.graph as graph:
            embeds = F.embedding(ids, self.embedding).float()
            if self.pooled:
                pool_mask = F.one_hot(ids.argmax(dim=-1), num_classes=self.sequence_length).unsqueeze(-1)
                return graph(embeds, pool_mask)
            return graph(embeds)


class StableDiffusion35Model:
    """SD3.5 using CLIP-L, CLIP-G, T5, DiT and VAE compute graphs."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.clip_l = PromptEncoder(
            root,
            cfg["text_encoders"]["clip_l"],
            cfg["tokenizers"]["clip_l"],
            weights["clip_l"],
            pooled=True,
        )
        self.clip_g = PromptEncoder(
            root,
            cfg["text_encoders"]["clip_g"],
            cfg["tokenizers"]["clip_g"],
            weights["clip_g"],
            pooled=True,
        )
        self.t5 = PromptEncoder(
            root,
            cfg["text_encoders"]["t5"],
            cfg["tokenizers"]["t5"],
            weights["t5"],
            pooled=False,
        )
        self.joint_attention_dim = cfg["conditioning"]["joint_attention_dim"]
        self.latent_channels = cfg["transformer"]["in_channels"]
        side = cfg["transformer"]["position_embedding_max_size"]
        self.position_grid = load_embedding(root / cfg["transformer"]["position_embedding_path"]).reshape(
            1, side, side, -1
        )
        self.bucket_configs = {b["tokens"]: b for b in cfg["transformer_buckets"]}
        self.transformer_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer"]),
                dynamic_tokens=bool(b.get("dynamic_tokens", False)),
                token_order=tuple(b.get("token_order", ())),
            )
            for b in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"])
        ]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae"]["scale_factor"],
        )
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched_cfg = json.loads((root / "scheduler/scheduler_config.json").read_text())
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg.get("schedule", sched_cfg))
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

    def condition(self, prompt):
        cl, pooled_l = self.clip_l.encode(prompt)
        cg, pooled_g = self.clip_g.encode(prompt)
        (t5,) = self.t5.encode(prompt)
        clips = torch.cat(
            [
                cl.reshape(1, -1, self.clip_l.hidden_size),
                cg.reshape(1, -1, self.clip_g.hidden_size),
            ],
            dim=-1,
        )
        clips = F.pad(clips, (0, self.joint_attention_dim - clips.shape[-1]))
        return torch.cat([clips, t5], dim=1), torch.cat([pooled_l, pooled_g], dim=-1)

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
        h, w = height // 16, width // 16
        count = h * w
        channels = self.latent_channels
        latents = torch.randn(1, channels, h * 2, w * 2, generator=torch.Generator().manual_seed(seed))
        grid = self.position_grid
        side = grid.shape[1]
        top, left = (side - h) // 2, (side - w) // 2
        position = pad_tokens(
            grid[:, top : top + h, left : left + w].reshape(1, count, -1),
            bucket.tokens,
        )
        text_count = positive[0].shape[1]
        bucket_cfg = self.bucket_configs[bucket.tokens]
        if bucket.dynamic_tokens:
            padded_text_len = int(bucket_cfg["padded_text_sequence_length"])
            mask = torch.cat(
                [key_mask(text_count, padded_text_len), key_mask(count, bucket.tokens)],
                dim=-1,
            )
            active_tokens = torch.tensor([padded_text_len + count], dtype=torch.int32)
            active_image_tokens = torch.tensor([count], dtype=torch.int32)
        else:
            mask = torch.cat(
                [key_mask(count, bucket.tokens), key_mask(text_count, text_count)],
                dim=-1,
            )
        scheduler = self.scheduler
        scheduler.set_timesteps(steps)

        def predict(condition, t):
            patches = latents.reshape(1, channels, h, 2, w, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, count, -1)
            if bucket.dynamic_tokens:
                pred = dit(
                    pad_tokens(patches, bucket.tokens),
                    *condition,
                    frequency(t),
                    position,
                    mask,
                    active_tokens,
                    active_image_tokens,
                )[0]
            else:
                pred = dit(
                    pad_tokens(patches, bucket.tokens),
                    *condition,
                    frequency(t),
                    position,
                    mask,
                )[0]
            return unpatchify(pred[:, :count], h * 2, w * 2, channels)

        with bucket.graph as dit:
            for i, t in enumerate(scheduler.timesteps):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                latents = scheduler.step(pred, t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        # The decoder dit already performs latent scaling and shifting.
        image = self.vae.decode(latents)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
