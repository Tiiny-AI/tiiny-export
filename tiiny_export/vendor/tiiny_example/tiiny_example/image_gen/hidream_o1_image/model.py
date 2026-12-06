import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import frequency, pad_tokens, to_image
from ..common.text import load_embedding
from .reference import ReferenceEncoder, RotaryEmbedding


logger = get_logger(__name__)


def _layer_slot(logical_layer: int, num_layers: int, order: str) -> int:
    if order == "linear":
        return logical_layer
    if order == "ping_pong":
        pairs = num_layers // 2
        if logical_layer < pairs * 2:
            return logical_layer // 2 if logical_layer % 2 == 0 else pairs + logical_layer // 2
        return logical_layer
    raise ValueError(f"Unsupported HiDream KV cache layer order: {order!r}")


def _ceil_64(value: int) -> int:
    return ((value + 63) // 64) * 64


def _prefill_mask(valid_len: int, padded_prefix: int, cache_capacity: int) -> np.ndarray:
    mask = np.full((1, 1, padded_prefix, cache_capacity), np.float16(-65504.0), dtype=np.float16)
    rows = np.arange(padded_prefix)[:, None]
    cols = np.arange(cache_capacity)[None, :]
    valid = (rows < valid_len) & (cols <= rows) & (cols < valid_len)
    mask[0, 0, valid] = np.float16(0.0)
    mask[0, 0, valid_len:, 0] = np.float16(0.0)
    return mask


def _denoiser_mask(valid_len: int, past_seq_length: int, active_image_tokens: int, cache_capacity: int) -> np.ndarray:
    mask = np.full((1, 1, 1, cache_capacity), np.float16(-65504.0), dtype=np.float16)
    mask[0, 0, 0, :valid_len] = np.float16(0.0)
    mask[0, 0, 0, past_seq_length : past_seq_length + active_image_tokens] = np.float16(0.0)
    return mask


class HiDreamO1ImageModel:
    """HiDream O1 RGB pixel flow, with host mRoPE and FlashFlowMatch sampling."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.root = root
        self.cfg = cfg
        self.weight_manifests = weights
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.patch_size = cfg["patch_size"]
        self.max_text_tokens = cfg["max_text_tokens"]
        self.image_position_fix_point = cfg["image_position_fix_point"]
        self.head_dim = cfg["head_dim"]
        self.timestep_dim = cfg["timestep_embedding"]["embedding_dim"]
        self.embedding = load_embedding(root / cfg["token_embedding_path"]).half()
        self.rope = RotaryEmbedding(cfg["head_dim"], cfg["rope_theta"], cfg["mrope_section"])
        self.reference_encoder = ReferenceEncoder(root, cfg, self.embedding, self.rope)
        self.tokenizer = self.reference_encoder.processor.tokenizer
        self.text_prefill_cfg = cfg.get("text_prefill")
        self.ref_text_prefill_cfg = cfg.get("reference_text_prefill")
        self.denoiser_bucket_cfgs = {b["tokens"]: b for b in cfg["denoiser_buckets"]}
        self.denoiser_buckets = [
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["denoiser"]),
                dynamic_tokens=bool(b.get("dynamic_tokens", False)),
            )
            for b in sorted(cfg["denoiser_buckets"], key=lambda b: b["tokens"])
        ]
        schedule = json.loads((root / "scheduler/scheduler_config.json").read_text())
        self.timesteps = schedule["timesteps"]
        self.noise_scale_start = schedule["noise_scale_start"]
        self.noise_scale_end = schedule["noise_scale_end"]
        self.noise_clip_std = schedule["noise_clip_std"]
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

    def _build_t2i_condition(self, prompt, width, height, capacity):
        patch, text_capacity = self.patch_size, self.max_text_tokens
        count = width // patch * (height // patch)
        tokenizer = self.tokenizer
        rendered = (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "<|boi_token|>"
        )
        ids = tokenizer(
            rendered,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=True,
            max_length=text_capacity,
        ).input_ids
        length = ids.shape[1]
        text = pad_tokens(F.embedding(ids, self.embedding), text_capacity)
        total = text_capacity + 1 + capacity
        positions = torch.zeros(3, total)
        positions[:, :length] = torch.arange(length)
        positions[:, text_capacity] = length
        start = text_capacity + 1
        base = self.image_position_fix_point
        positions[0, start : start + count] = base
        positions[1, start : start + count] = base + torch.arange(height // patch).repeat_interleave(width // patch)
        positions[2, start : start + count] = base + torch.arange(width // patch).repeat(height // patch)
        cos, sin = self.rope(positions)
        mask = torch.full((1, 1, total, total), -65504.0)
        mask[0, 0, :length, :length] = torch.triu(torch.full((length, length), -65504.0), diagonal=1)
        end = start + count
        mask[..., text_capacity:end, :length] = 0
        mask[..., text_capacity:end, text_capacity:end] = 0
        # Padded query rows retain one visible key without exposing padded
        # keys to valid queries.
        mask[..., length:text_capacity, 0] = 0
        mask[..., end:, 0] = 0
        return text, cos, sin, mask, length

    def condition(self, prompt, width, height, capacity):
        return self._build_t2i_condition(prompt, width, height, capacity)[:4]

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        width=2048,
        height=2048,
        steps=None,
        guidance_scale=None,
        negative_prompt="",
        seed=42,
        images=None,
    ):
        started = time.perf_counter()
        patch = self.patch_size
        count = width // patch * (height // patch)
        guidance = self.default_guidance_scale if guidance_scale is None else guidance_scale
        reference = None
        is_cached = False
        if images:
            bucket, reference, positive, negative = self.reference_encoder.prepare(
                prompt,
                images,
                width,
                height,
                negative_prompt=(negative_prompt or " ") if guidance != 1 else None,
            )
            capacity = bucket.target_tokens
        else:
            bucket = select_bucket(self.denoiser_buckets, count)
            capacity = bucket.tokens
            is_cached = bool(self.denoiser_bucket_cfgs[capacity].get("cached_text_prefix", False))
            positive = self._build_t2i_condition(prompt, width, height, capacity)
            negative = (
                self._build_t2i_condition(negative_prompt or " ", width, height, capacity) if guidance != 1 else None
            )
        times = self.timesteps
        if steps is not None:
            if not 1 <= steps <= len(times):
                raise ValueError("Requested steps exceed the FlashFlowMatch schedule")
            times = times[:steps]
        # The native Dev recipe uses deterministic FlowMatch for single-image editing.
        editing = bool(images) and len(images) == 1
        generator = torch.Generator().manual_seed(seed + 1)
        noise_scale = 8.0 if editing else self.noise_scale_start
        latents = torch.randn(1, 3, height, width, generator=generator) * noise_scale

        if is_cached:
            image = self._generate_cached_t2i(
                bucket=bucket,
                bucket_cfg=self.denoiser_bucket_cfgs[capacity],
                positive=positive,
                negative=negative,
                width=width,
                height=height,
                count=count,
                capacity=capacity,
                times=times,
                guidance=guidance,
                latents=latents,
                generator=generator,
            )
            logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
            return image

        denoiser = bucket.graph.load()

        def predict(condition, t):
            text, cos, sin, mask = condition[:4]
            pixels = (
                latents.reshape(1, 3, height // patch, patch, width // patch, patch)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(1, count, -1)
            )
            pixels = pad_tokens(pixels, capacity)
            if reference is not None:
                pixels = torch.cat([pixels, reference], dim=1)
            timestep = frequency(1000 - t, self.timestep_dim)
            if images:
                deepstack = condition[4]
                pred = denoiser(
                    text,
                    pixels,
                    timestep,
                    cos,
                    sin,
                    mask,
                    deepstack[0],
                    deepstack[1],
                    deepstack[2],
                )[0]
            else:
                pred = denoiser(text, pixels, timestep, cos, sin, mask)[0]
            return (
                pred[:, :count]
                .reshape(1, height // patch, width // patch, 3, patch, patch)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(1, 3, height, width)
            )

        try:
            for i, t in enumerate(times):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                sigma = times[i + 1] / 1000 if i + 1 < len(times) else 0
                if editing:
                    current_sigma = t / 1000
                    velocity = (pred - latents) / max(current_sigma, 0.001)
                    latents += (current_sigma - sigma) * velocity
                    logger.info("Denoise %d/%d", i + 1, len(times))
                    continue
                noise = torch.randn(latents.shape, generator=generator)
                clip = self.noise_clip_std * noise.std()
                noise = noise.clamp(-clip, clip)
                alpha = i / max(len(times) - 1, 1)
                scale = self.noise_scale_start * (1 - alpha) + self.noise_scale_end * alpha
                latents = (1 - sigma) * pred + sigma * scale * noise
                logger.info("Denoise %d/%d", i + 1, len(times))
        finally:
            denoiser.close()
        image = to_image(latents)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image

    def _generate_cached_t2i(
        self,
        *,
        bucket,
        bucket_cfg,
        positive,
        negative,
        width,
        height,
        count,
        capacity,
        times,
        guidance,
        latents,
        generator,
    ):
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()
        patch = self.patch_size
        prefill_cfg = self.text_prefill_cfg
        prefix_cap = int(prefill_cfg.get("text_tokens", self.max_text_tokens))
        padded_prefix = int(prefill_cfg["padded_tokens"])
        image_capacity = int(bucket_cfg["image_capacity"])
        cache_capacity = int(bucket_cfg["total_tokens"])
        prefill_order = prefill_cfg.get("kv_cache_layer_order", "linear")
        denoiser_order = bucket_cfg.get("kv_cache_layer_order", "ping_pong")
        active_name = bucket_cfg.get("active_tokens_input", "active_image_tokens")
        kv_store_name = bucket_cfg.get("kv_store_length_input", "kv_store_length")
        total_active_name = bucket_cfg.get("total_active_tokens_input", "total_active_tokens")
        past_seq_name = bucket_cfg.get("past_seq_length_input", "past_seq_length")

        prefill_path = str(self.root / prefill_cfg["hmm_path"])
        prefill_info = json.loads(tcim.runtime.load_model_info(prefill_path))
        prefill_named = {
            "text_embeds",
            "position_cos",
            "position_sin",
            "attention_mask",
            "past_seq_length",
            "current_input_length",
            "sdk_scratch",
        }
        prefill_caches = [t["name"] for t in prefill_info["input"] if t["name"] not in prefill_named]
        denoiser_info = json.loads(tcim.runtime.load_model_info(bucket.graph.path))
        denoiser_named = {
            "pixel_patches",
            "timestep_frequency",
            "position_cos",
            "position_sin",
            "attention_mask",
            past_seq_name,
            active_name,
            kv_store_name,
            total_active_name,
            "sdk_scratch",
        }
        denoiser_caches = [t["name"] for t in denoiser_info["input"] if t["name"] not in denoiser_named]
        if len(prefill_caches) != len(denoiser_caches):
            raise RuntimeError(
                f"HiDream prefill/denoiser cache count mismatch: {len(prefill_caches)} vs {len(denoiser_caches)}"
            )
        num_layers = len(prefill_caches) // 2

        wm = tcim.runtime.WeightManager(0)
        packages = []
        installed = set()
        for key in ("text_prefill", "denoiser"):
            rel = self.weight_manifests.get(key)
            if rel:
                wpath = str((self.root / rel).resolve())
                if wpath not in installed:
                    pkg = tcim.runtime.WeightPackage(wpath)
                    pkg.install(wm, pkg.hashes)
                    packages.append(pkg)
                    installed.add(wpath)

        branches = []
        denoiser_model = None
        predict_branch = None
        try:
            for cond in [positive, *([negative] if negative is not None else [])]:
                text, cos, sin, _, valid_len = cond
                past_seq_length = min(prefix_cap, _ceil_64(valid_len))
                active_image_tokens = 1 + count
                kv_store_length = min(image_capacity, _ceil_64(active_image_tokens))
                total_active_tokens = past_seq_length + active_image_tokens

                prefill_model = tcim.runtime.load(prefill_path, option=tcim.runtime.Option(wm))
                zero_cache = {}
                for cname in prefill_caches:
                    info = prefill_model.get_input_info(cname)
                    key = (tuple(info.shape), np.dtype(info.dtype).str)
                    buf = zero_cache.get(key)
                    if buf is None:
                        buf = np.zeros(tuple(info.shape), dtype=info.dtype)
                        zero_cache[key] = buf
                    prefill_model.set_input(cname, buf)

                p_cos = np.ones((1, padded_prefix, self.head_dim), dtype=np.float16)
                p_cos[:, :prefix_cap] = cos[:, :prefix_cap].half().numpy()
                p_sin = np.zeros((1, padded_prefix, self.head_dim), dtype=np.float16)
                p_sin[:, :prefix_cap] = sin[:, :prefix_cap].half().numpy()
                p_mask = _prefill_mask(valid_len, padded_prefix, cache_capacity)

                prefill_model.set_input("text_embeds", np.ascontiguousarray(text.half().numpy()))
                prefill_model.set_input("position_cos", p_cos)
                prefill_model.set_input("position_sin", p_sin)
                prefill_model.set_input("attention_mask", p_mask)
                prefill_model.set_input("past_seq_length", np.asarray([0], dtype=np.int32))
                prefill_model.set_input("current_input_length", np.asarray([past_seq_length], dtype=np.int32))
                prefill_model.run()
                prefill_model.sync()

                d_cos = np.ones((1, image_capacity, self.head_dim), dtype=np.float16)
                d_cos[:, : 1 + count] = cos[:, prefix_cap : prefix_cap + 1 + count].half().numpy()
                d_sin = np.zeros((1, image_capacity, self.head_dim), dtype=np.float16)
                d_sin[:, : 1 + count] = sin[:, prefix_cap : prefix_cap + 1 + count].half().numpy()
                d_mask = _denoiser_mask(valid_len, past_seq_length, active_image_tokens, cache_capacity)
                branches.append(
                    (
                        prefill_model,
                        d_cos,
                        d_sin,
                        d_mask,
                        past_seq_length,
                        active_image_tokens,
                        kv_store_length,
                        total_active_tokens,
                    )
                )

            opt = tcim.runtime.Option(wm)
            opt.set_dummy_tensors(denoiser_caches)
            denoiser_model = tcim.runtime.load(bucket.graph.path, option=opt)

            def predict_branch(branch, t):
                (
                    prefill_model,
                    d_cos,
                    d_sin,
                    d_mask,
                    past_seq_length,
                    active_image_tokens,
                    kv_store_length,
                    total_active_tokens,
                ) = branch
                for layer in range(num_layers):
                    src_slot = _layer_slot(layer, num_layers, prefill_order)
                    dst_slot = _layer_slot(layer, num_layers, denoiser_order)
                    denoiser_model.set_dev_input(
                        denoiser_caches[dst_slot * 2],
                        prefill_model.get_dev_input(prefill_caches[src_slot * 2]),
                    )
                    denoiser_model.set_dev_input(
                        denoiser_caches[dst_slot * 2 + 1],
                        prefill_model.get_dev_input(prefill_caches[src_slot * 2 + 1]),
                    )
                patches = (
                    latents.reshape(1, 3, height // patch, patch, width // patch, patch)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(1, count, -1)
                )
                patches = pad_tokens(patches, capacity).half().numpy()
                timestep = frequency(1000 - t, self.timestep_dim).half().numpy()
                denoiser_model.set_input("pixel_patches", np.ascontiguousarray(patches))
                denoiser_model.set_input("timestep_frequency", np.ascontiguousarray(timestep))
                denoiser_model.set_input("position_cos", d_cos)
                denoiser_model.set_input("position_sin", d_sin)
                denoiser_model.set_input("attention_mask", d_mask)
                denoiser_model.set_input(past_seq_name, np.asarray([past_seq_length], dtype=np.int32))
                denoiser_model.set_input(active_name, np.asarray([active_image_tokens], dtype=np.int32))
                denoiser_model.set_input(kv_store_name, np.asarray([kv_store_length], dtype=np.int32))
                denoiser_model.set_input(total_active_name, np.asarray([total_active_tokens], dtype=np.int32))
                denoiser_model.run()
                denoiser_model.sync()
                pred = torch.from_numpy(denoiser_model.get_output("x_pred").numpy()).float().clone()
                return (
                    pred[:, :count]
                    .reshape(1, height // patch, width // patch, 3, patch, patch)
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(1, 3, height, width)
                )

            for i, t in enumerate(times):
                pred = predict_branch(branches[0], t)
                if len(branches) > 1:
                    uncond = predict_branch(branches[1], t)
                    pred = uncond + guidance * (pred - uncond)
                sigma = times[i + 1] / 1000 if i + 1 < len(times) else 0
                noise = torch.randn(latents.shape, generator=generator)
                clip = self.noise_clip_std * noise.std()
                noise = noise.clamp(-clip, clip)
                alpha = i / max(len(times) - 1, 1)
                scale = self.noise_scale_start * (1 - alpha) + self.noise_scale_end * alpha
                latents = (1 - sigma) * pred + sigma * scale * noise
                logger.info("Denoise %d/%d", i + 1, len(times))
            return to_image(latents)
        finally:
            predict_branch = None
            denoiser_model = None
            branches.clear()
            gc.collect()
            for pkg in packages:
                try:
                    pkg.uninstall(wm, pkg.hashes)
                except Exception:
                    pass
                try:
                    pkg.close()
                except Exception:
                    pass
