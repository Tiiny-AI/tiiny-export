import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoProcessor

from tiiny_example.common.logging import get_logger
from tiiny_example.llm.qwen3_vl.rope import get_mrope_position_ids

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import frequency, pad_tokens
from ..common.text import load_embedding, load_scheduler
from ..common.vae import TiledVAE
from ..common.vision import vision_inputs


logger = get_logger(__name__)


SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."


class QwenImage21Model:
    """Qwen Image 2.1 with cached DiT text prefix and read-only target graphs."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        cache = cfg["transformer_cache"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg.get("default_guidance_scale", 1.0)
        self.text_cache_capacity = cfg["text_cache_capacity"]
        self.text_prefill_length = cfg["text_prefill_length"]
        self.deepstack_taps = cfg["deepstack_taps"]
        self.vision_grid_side = cfg["vision"]["num_grid_per_side"]
        self.latent_channels = cfg["latent_channels"]
        self.prefix_capacity = cache["prefix_capacity"]
        self.max_condition_images = cache["max_condition_images"]
        self.max_condition_pixels = cache["max_condition_pixels"]
        self.processor = AutoProcessor.from_pretrained(root / cfg["tokenizer_dir"], local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.image_token = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.drop_index = len(
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        self.embedding = load_embedding(root / cfg["token_embedding_path"]).half()
        self.text_encoder = Graph(root / cfg["text_encoder_hmm_path"], root / weights["text_encoder"])
        self.text_prefix = Graph(
            root / cache["text_prefill_hmm_path"],
            root / weights["transformer_prefix_text"],
        )
        self.vision_buckets = [
            TokenBucket(
                b["max_patch_tokens"],
                Graph(root / b["hmm_path"], root / weights["vision"]),
            )
            for b in sorted(cfg["vision_buckets"], key=lambda b: b["max_patch_tokens"])
        ]
        self.image_prefill_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer_prefix_image"]),
            )
            for b in sorted(cache["image_prefill_buckets"], key=lambda b: b["tokens"])
        ]
        self.target_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer_target_image"]),
            )
            for b in sorted(cache["target_buckets"], key=lambda b: b["tokens"])
        ]
        size = cfg["vae_tile_size"]
        decoder = [
            {
                "hmm_path": cfg["vae_decoder_hmm_path"],
                "width": size,
                "height": size,
                "latent_overlap": size // 16 // 4,
            }
        ]
        encoder = [
            {
                "hmm_path": cfg["vae_encoder_hmm_path"],
                "width": size,
                "height": size,
                "latent_overlap": size // 16 // 4,
            }
        ]
        self.vae = TiledVAE(
            root,
            decoder,
            weights["vae_decoder"],
            scale=cfg["vae_scale_factor"],
            encoder_tiles=encoder,
            encoder_weights=weights["vae_encoder"],
        )
        self.rope_frequencies = tuple(
            cfg["rope_theta"] ** (-torch.arange(0, dim, 2).float() / dim) for dim in cfg["rope_axes_dim"]
        )
        self.scheduler = load_scheduler(root / "scheduler/scheduler_config.json")
        sc = self.scheduler.config
        self.base_shift = sc.get("base_shift", 0.5)
        self.base_image_tokens = sc.get("base_image_seq_len", 256)
        self.shift_slope = (sc.get("max_shift", 1.15) - self.base_shift) / (
            sc.get("max_image_seq_len", 4096) - self.base_image_tokens
        )
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

    def condition(self, prompt, images=None):
        tokenizer = self.tokenizer
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        drop = self.drop_index
        if images:
            tags = " ".join(f"<image{i + 1}><|vision_start|><|image_pad|><|vision_end|>" for i in range(len(images)))
            messages[1]["content"] = tags + prompt
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = self.processor(text=[text], images=images, do_resize=False, return_tensors="pt")
            ids = encoded.input_ids
        else:
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] > self.text_cache_capacity:
            raise ValueError("Prompt exceeds the text encoder cache")
        embeds = F.embedding(ids, self.embedding)
        taps = [torch.zeros_like(embeds) for _ in range(self.deepstack_taps)]
        image_token = self.image_token
        slots = ids[0] == image_token
        grids = encoded.image_grid_thw if images else None
        positions = get_mrope_position_ids(ids, grids, image_token)
        if images:
            patch_offset = slot_offset = 0
            slot_positions = slots.nonzero(as_tuple=True)[0]
            for grid in grids:
                count = int(grid.prod())
                bucket = select_bucket(self.vision_buckets, count)
                graph = bucket.graph.load()
                try:
                    outputs = graph(
                        *vision_inputs(
                            encoded.pixel_values[patch_offset : patch_offset + count],
                            grid[None],
                            bucket.tokens,
                            self.vision_grid_side,
                        )
                    )
                finally:
                    graph.close()
                length = count // 4
                indexes = slot_positions[slot_offset : slot_offset + length]
                if indexes.numel() != length:
                    raise ValueError("Vision placeholder count disagrees with image grid")
                embeds[0, indexes] = outputs[0].reshape(-1, embeds.shape[-1])[:length].to(embeds.dtype)
                for tap, output in zip(taps, outputs[1:]):
                    tap[0, indexes] = output.reshape(-1, embeds.shape[-1])[:length].to(tap.dtype)
                patch_offset += count
                slot_offset += length
            if slot_offset != int(slots.sum()):
                raise ValueError("Unexpected reference image placeholder count")
        graph = self.text_encoder.load()
        chunk = self.text_prefill_length
        projected = []
        try:
            for start in range(0, ids.shape[1], chunk):
                valid = min(chunk, ids.shape[1] - start)
                states = pad_tokens(embeds[:, start : start + valid], chunk)
                pos = [
                    pad_tokens(positions[axis, :, start : start + valid], chunk).reshape(graph.input_shapes[1 + axis])
                    for axis in range(3)
                ]
                visual = [pad_tokens(tap[:, start : start + valid], chunk) for tap in taps]
                out = graph(
                    states,
                    pos[0],
                    pos[1],
                    pos[2],
                    visual[0],
                    visual[1],
                    visual[2],
                    torch.tensor([start], dtype=torch.int32),
                    torch.tensor([valid], dtype=torch.int32),
                )[0]
                projected.append(out[:, :valid])
        finally:
            graph.close()
        return torch.cat(projected, dim=1)[:, drop:], slots[drop:]

    def rotary(self, segments, h, w):
        axes = [[], [], []]
        position = 0
        for kind, values, grid in [*segments, ("image", None, (h, w))]:
            if kind == "text":
                length = values.shape[1]
                indexes = torch.arange(position, position + length)
                for axis in axes:
                    axis.append(indexes)
                position += length
            else:
                gh, gw = grid
                axes[0].append(torch.full((gh * gw,), position))
                axes[1].append((torch.arange(gh) - (gh - gh // 2)).repeat_interleave(gw))
                axes[2].append((torch.arange(gw) - (gw - gw // 2)).repeat(gh))
                position += max(gh, gw)
        axes = [torch.cat(axis) for axis in axes]
        angles = []
        for positions, inv in zip(axes, self.rope_frequencies):
            angles.append(positions[:, None].float() * inv)
        angles = torch.cat(angles, dim=-1)
        angles = torch.cat([angles, angles], dim=-1).reshape(1, -1, 1, 128)
        return angles.cos(), angles.sin()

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
        images=None,
    ):
        started = time.perf_counter()
        steps = self.default_steps if steps is None else steps
        guidance = self.default_guidance_scale if guidance_scale is None else guidance_scale
        use_cfg = guidance != 1
        bucket = select_bucket(self.target_buckets, width // 16 * (height // 16))
        references, reference_latents = [], []
        paths = images or []
        if len(paths) > self.max_condition_images:
            raise ValueError("Too many reference images")
        total_pixels = 0
        area = min(1024 * 1024, self.max_condition_pixels // max(len(paths), 1))
        for source in paths:
            with Image.open(source) as source_image:
                source_image = ImageOps.exif_transpose(source_image).convert("RGBA")
                ratio = source_image.width / source_image.height
                rw = max(32, round(math.sqrt(area * ratio) / 32) * 32)
                rh = max(32, round(math.sqrt(area / ratio) / 32) * 32)
                while rw * rh > area:
                    if rw >= rh and rw > 32:
                        rw -= 32
                    else:
                        rh -= 32
                if max(rw, rh) > 2048:
                    raise ValueError("Reference aspect ratio exceeds the vision rotary table (2048-pixel side)")
                rgba = source_image.resize((rw, rh), Image.Resampling.LANCZOS)
            total_pixels += rw * rh
            if total_pixels > self.max_condition_pixels:
                raise ValueError("Reference images exceed the pixel budget")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            references.append(white)
            latent = self.vae.encode(rgba)
            reference_latents.append(latent.flatten(2).transpose(1, 2))

        h, w = height // 16, width // 16
        count = h * w
        chunk = self.text_prefill_length

        def prepare_branch(branch_prompt):
            conditioning, slots = self.condition(branch_prompt, references)
            segments = []
            cursor = 0
            for image, latent in zip(references, reference_latents):
                start = int(slots[cursor:].nonzero(as_tuple=True)[0][0]) + cursor
                if start > cursor:
                    segments.append(("text", conditioning[:, cursor:start], None))
                length_img = image.width // 32 * (image.height // 32)
                if not slots[start : start + length_img].all():
                    raise ValueError("Image placeholders must be contiguous")
                segments.append(("image", latent, (image.height // 16, image.width // 16)))
                cursor = start + length_img
            if cursor < conditioning.shape[1]:
                segments.append(("text", conditioning[:, cursor:], None))
            length = sum(values.shape[1] for _, values, _ in segments)
            if length > self.prefix_capacity:
                raise ValueError("Expanded reference prefix exceeds the DiT cache")
            cos, sin = self.rotary(segments, h, w)
            tc = torch.ones(1, bucket.tokens, 1, 128)
            ts = torch.zeros_like(tc)
            tc[:, :count] = cos[:, length:]
            ts[:, :count] = sin[:, length:]
            return segments, length, cos, sin, tc, ts

        pos_branch = prepare_branch(prompt)
        neg_branch = prepare_branch(negative_prompt if negative_prompt else " ") if use_cfg else None
        prefix = self.text_prefix.load()
        zero_frequency = frequency(torch.tensor([0.0, 0.0]))
        target = None
        try:
            target = bucket.graph.load(prefix.manager, cache_source=prefix)

            def fill_prefix(branch):
                segments, _, cos, sin, _, _ = branch
                offset = 0
                for kind, values, _ in segments:
                    image_prefix = None
                    capacity = chunk
                    if kind == "image":
                        entry = select_bucket(self.image_prefill_buckets, values.shape[1])
                        capacity = entry.tokens
                        image_prefix = entry.graph.load(prefix.manager, cache_source=prefix)
                    try:
                        for start in range(0, values.shape[1], capacity):
                            valid = min(capacity, values.shape[1] - start)
                            pc = torch.ones(1, capacity, 1, 128)
                            ps = torch.zeros_like(pc)
                            pc[:, :valid] = cos[:, offset : offset + valid]
                            ps[:, :valid] = sin[:, offset : offset + valid]
                            states = pad_tokens(values[:, start : start + valid], capacity)
                            past_length = torch.tensor([offset], dtype=torch.int32)
                            current_length = torch.tensor([valid], dtype=torch.int32)
                            if kind == "image":
                                mask = torch.full(image_prefix.input_shapes[4], -65504.0)
                                mask[..., : offset + valid] = 0
                                image_prefix(
                                    states,
                                    zero_frequency,
                                    pc,
                                    ps,
                                    mask,
                                    past_length,
                                    current_length,
                                )
                            else:
                                prefix(
                                    states,
                                    zero_frequency,
                                    pc,
                                    ps,
                                    past_length,
                                    current_length,
                                )
                            offset += valid
                    finally:
                        if image_prefix:
                            image_prefix.close()

            def make_mask(length):
                # Read-only KVCache packs the valid prefix followed by
                # current target rows, then padding.
                mask = torch.full(target.input_shapes[4], -65504.0)
                mask[..., : length + count] = 0
                return mask

            def predict(branch, t, latents_in, mask, *, prefill_cache):
                if prefill_cache:
                    fill_prefix(branch)
                _, length, _, _, tc, ts = branch
                args = [
                    pad_tokens(latents_in, bucket.tokens),
                    frequency(torch.tensor([t, 0.0])),
                    tc,
                    ts,
                    mask,
                    torch.tensor([length], dtype=torch.int32),
                    torch.tensor([count], dtype=torch.int32),
                ]
                if "active_tokens" in target.input_names:
                    args.append(torch.tensor([count], dtype=torch.int32))
                return target(*args)[0][:, :count]

            pos_mask = make_mask(pos_branch[1])
            neg_mask = make_mask(neg_branch[1]) if use_cfg else None
            if not use_cfg:
                fill_prefix(pos_branch)
            channels = self.latent_channels
            noise = torch.randn(1, channels, h, w, generator=torch.Generator().manual_seed(seed))
            latents = noise.flatten(2).transpose(1, 2)
            scheduler = self.scheduler
            mu = self.base_shift + (count - self.base_image_tokens) * self.shift_slope
            scheduler.set_timesteps(sigmas=torch.linspace(1, 1 / steps, steps).numpy(), mu=mu)
            for i, t in enumerate(scheduler.timesteps):
                pred = predict(pos_branch, t, latents, pos_mask, prefill_cache=use_cfg)
                if use_cfg:
                    uncond = predict(neg_branch, t, latents, neg_mask, prefill_cache=True)
                    pred = uncond + guidance * (pred - uncond)
                latents = scheduler.step(pred, t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        finally:
            if target:
                target.close()
            prefix.close()
        image = self.vae.decode(latents.transpose(1, 2).reshape(1, channels, h, w))
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
