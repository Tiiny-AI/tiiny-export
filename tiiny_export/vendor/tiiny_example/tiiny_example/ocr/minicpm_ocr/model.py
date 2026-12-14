"""MiniCPM-OCR runtime for Craft hybrid GDN/SigLIP packages."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir


logger = get_logger(__name__)


def _ensure_divide(length: float, divisor: int) -> int:
    """Round ``length`` to the nearest positive multiple of ``divisor`` using Python ties-to-even."""
    scaled = length / divisor
    lower = math.floor(scaled)
    fraction = scaled - lower
    rounded = lower
    if fraction > 0.5 or (fraction == 0.5 and lower % 2 != 0):
        rounded = lower + 1
    return max(divisor, int(rounded) * divisor)


def _best_size(
    height: float,
    width: float,
    *,
    scale_resolution: int,
    patch_alignment: int,
    upscale: bool,
) -> tuple[int, int]:
    if height * width > float(scale_resolution) * scale_resolution or upscale:
        aspect = width / height
        height = math.floor(scale_resolution / math.sqrt(aspect))
        width = math.floor(height * aspect)
    return _ensure_divide(height, patch_alignment), _ensure_divide(width, patch_alignment)


def slice_minicpm_ocr_image(
    image: Image.Image,
    *,
    scale_resolution: int = 448,
    patch_size: int = 14,
    max_slice_nums: int = 9,
    slice_mode: bool = True,
) -> tuple[int, int, list[Image.Image]]:
    """Slice ``image`` into an overview image plus grid crops."""
    rgb = image.convert("RGB")
    patch_alignment = 2 * patch_size
    if scale_resolution <= 0 or patch_alignment <= 0 or not 1 <= max_slice_nums <= 9:
        raise ValueError("Invalid MiniCPM-OCR image slicing configuration")

    img_w, img_h = rgb.size
    multiple = min(max_slice_nums, int(math.ceil((img_w * img_h) / float(scale_resolution * scale_resolution))))
    best_rows, best_cols = 0, 0
    if slice_mode and multiple > 1:
        log_ratio = math.log(img_w / img_h)
        best_error = float("inf")
        for count in range(multiple - 1, multiple + 2):
            if count <= 1 or count > max_slice_nums:
                continue
            for cols in range(1, count + 1):
                if count % cols != 0:
                    continue
                rows = count // cols
                error = abs(log_ratio - math.log(cols / rows))
                if error < best_error or (error == best_error and rows > best_rows):
                    best_rows, best_cols, best_error = rows, cols, error

    src_h, src_w = _best_size(
        img_h,
        img_w,
        scale_resolution=scale_resolution,
        patch_alignment=patch_alignment,
        upscale=(best_rows == 0),
    )
    tiles: list[Image.Image] = [rgb.resize((src_w, src_h), Image.Resampling.BICUBIC)]
    if best_rows > 0:
        tile_h = _ensure_divide(img_h, best_rows) / float(best_rows)
        tile_w = _ensure_divide(img_w, best_cols) / float(best_cols)
        ref_h, ref_w = _best_size(
            tile_h,
            tile_w,
            scale_resolution=scale_resolution,
            patch_alignment=patch_alignment,
            upscale=True,
        )
        refined = rgb.resize((ref_w * best_cols, ref_h * best_rows), Image.Resampling.BICUBIC)
        for row in range(best_rows):
            for col in range(best_cols):
                tiles.append(refined.crop((col * ref_w, row * ref_h, (col + 1) * ref_w, (row + 1) * ref_h)))
    return best_rows, best_cols, tiles


def format_image_placeholders(
    rows: int,
    cols: int,
    tiles: Sequence[Image.Image],
    *,
    patch_size: int,
    use_image_id: bool,
    image_index: int,
    image_token: str = "<|image_pad|>",
) -> str:
    """Build MiniCPM-OCR overview + slice placeholder tags."""
    if not tiles or (rows > 0 and len(tiles) != 1 + rows * cols):
        raise ValueError("Invalid MiniCPM-OCR tile sequence")

    def _tokens(tile: Image.Image) -> int:
        w, h = tile.size
        return (w // patch_size) * (h // patch_size) // 4

    parts: list[str] = []
    if use_image_id:
        parts.append(f"<image_id>{image_index}</image_id>")
    parts.append(f"<image>{image_token * _tokens(tiles[0])}</image>")
    for row in range(rows):
        if row > 0:
            parts.append("\n")
        for col in range(cols):
            count = _tokens(tiles[1 + row * cols + col])
            parts.append(f"<slice>{image_token * count}</slice>")
    return "".join(parts)


def make_vision_inputs(
    tile: Image.Image,
    *,
    capacity: int,
    patch_size: int = 14,
    base_grid: int = 70,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
) -> tuple[dict[str, torch.Tensor], int]:
    """Convert an RGB tile into 2x2 window-major packed MiniCPM-OCR ViT tensors."""
    arr = np.asarray(tile.convert("RGB"), dtype=np.float32) / 255.0
    mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 3)
    norm = torch.from_numpy((arr - mean) / std).permute(2, 0, 1).contiguous()

    height, width = norm.shape[-2:]
    if height <= 0 or width <= 0 or height % (2 * patch_size) or width % (2 * patch_size):
        raise ValueError("Tile dimensions must be positive multiples of 2 * patch_size")
    grid_h, grid_w = height // patch_size, width // patch_size
    count = grid_h * grid_w
    if capacity <= 0 or count > capacity:
        raise ValueError(f"Patch count {count} exceeds vision bucket capacity {capacity}")

    order = torch.arange(count).view(grid_h // 2, 2, grid_w // 2, 2).permute(0, 2, 1, 3).reshape(-1)
    patches = F.unfold(norm.unsqueeze(0), kernel_size=patch_size, stride=patch_size)
    patches = patches[0].transpose(0, 1)[order].reshape(count, 3, patch_size, patch_size)

    pixels = torch.zeros((capacity, 3, patch_size, patch_size), dtype=torch.float16)
    pixels[:count] = patches.to(torch.float16)
    pixels = pixels.permute(1, 2, 0, 3).reshape(1, 3, patch_size, capacity * patch_size).contiguous()

    boundaries = torch.arange(1 / base_grid, 1.0, 1 / base_grid, dtype=torch.float32)
    rows = torch.bucketize(torch.arange(grid_h, dtype=torch.float32) / grid_h, boundaries, right=True)
    cols = torch.bucketize(torch.arange(grid_w, dtype=torch.float32) / grid_w, boundaries, right=True)
    positions = torch.zeros((1, capacity), dtype=torch.int32)
    positions[0, :count] = (rows[:, None] * base_grid + cols).flatten()[order].to(torch.int32)

    mask = torch.full((1, 1, 1, capacity), torch.finfo(torch.float16).min, dtype=torch.float16)
    mask[..., :count] = 0.0
    return {"pixel_values": pixels, "position_ids": positions, "attention_mask": mask}, count // 4


@dataclass(frozen=True)
class _VisionBucket:
    max_patch_tokens: int
    max_image_tokens: int
    session: Any


class MiniCPMOcrModel(SessionOwner):
    """Execute exported Craft/ONNX MiniCPM-OCR packages."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.prefill_length = int(config["prefill_length"])
        self.hidden_size = int(config["embedding_len"])
        self.image_token_id = int(config["image_token_id"])
        self.patch_size = int(config["vision_patch_size"])
        self.position_grid = int(config["vision_position_grid"])

        proc_cfg = config.get("image_processor") or {}
        self.scale_resolution = int(proc_cfg.get("scale_resolution", 448))
        self.max_slice_nums = int(proc_cfg.get("max_slice_nums", 9))
        self.slice_mode = bool(proc_cfg.get("slice_mode", True))
        self.use_image_id = bool(proc_cfg.get("use_image_id", True))
        self.image_mean = tuple(float(x) for x in proc_cfg.get("image_mean", (0.5, 0.5, 0.5)))
        self.image_std = tuple(float(x) for x in proc_cfg.get("image_std", (0.5, 0.5, 0.5)))

        hf_dir = self.model_dir / config.get("hf_model_path", config.get("tokenizer_dir", "."))
        self.tokenizer = build_tokenizer_from_dir(self.model_dir / config.get("tokenizer_dir", config["hf_model_path"]))
        self.embedding_weight = (
            load_file(str(self.model_dir / config["token_embedding_path"]))["weight"].to(torch.float16).contiguous()
        )

        install_weight_packages(config, self.model_dir, self.weight_manager)

        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None
        self.prefill = self.open_session(
            self.model_dir / config["prefill_path"],
            ports_path=prefill_ports,
        )
        self.decode = self.open_session(
            self.model_dir / config["decode_path"],
            ports_path=decode_ports,
            dummy_all_caches=True,
        )
        self._cache_names: list[str] = []
        self._state_names: list[str] = []
        if isinstance(self.prefill, CraftSession) and isinstance(self.decode, CraftSession):
            self.prefill.bind_shared_caches(self.decode)
        else:
            self._cache_names = [
                name for name in self.prefill.input_names if name.startswith("past_") or "cache_input" in name
            ]
            self._state_names = [
                name
                for name in self._cache_names
                if name.startswith(("past_conv_cache_", "past_recurrent_state_"))
            ]
            for sess in (self.prefill, self.decode):
                pairs = {}
                for name in self._state_names:
                    out_name = name.replace("past_conv_cache_", "conv_cache_out_").replace(
                        "past_recurrent_state_", "recurrent_state_out_"
                    )
                    if sess.has_output(out_name):
                        pairs[name] = out_name
                if pairs:
                    sess.configure_state(pairs)
            self.prefill.share_caches(self.decode, self._cache_names)

        self.pos_ndim_prefill = len(self.prefill.input_shape("position_ids"))
        self.pos_ndim_decode = len(self.decode.input_shape("position_ids"))

        buckets: list[_VisionBucket] = []
        for entry in config["models"]:
            vports = self.model_dir / entry["vision_ports_path"] if entry.get("vision_ports_path") else None
            vsession = self.open_session(
                self.model_dir / entry["hmm_vision_path"],
                ports_path=vports,
            )
            buckets.append(
                _VisionBucket(
                    max_patch_tokens=int(entry["max_patch_tokens"]),
                    max_image_tokens=int(entry["max_image_tokens"]),
                    session=vsession,
                )
            )
        buckets.sort(key=lambda item: item.max_patch_tokens)
        self.vision_buckets = tuple(buckets)

        eos_ids: set[int] = set()
        gen_path = hf_dir / "generation_config.json"
        if gen_path.is_file():
            raw_eos = json.loads(gen_path.read_text(encoding="utf-8")).get("eos_token_id")
            if isinstance(raw_eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in raw_eos)
            elif raw_eos is not None:
                eos_ids.add(int(raw_eos))
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))
        self.eos_token_ids = eos_ids
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - t0)

    def _encode_tile(self, tile: Image.Image) -> torch.Tensor:
        w, h = tile.size
        patch_count = (w // self.patch_size) * (h // self.patch_size)
        bucket = next((b for b in self.vision_buckets if b.max_patch_tokens >= patch_count), None)
        if bucket is None:
            raise ValueError(f"Tile with {patch_count} patches exceeds exported MiniCPM-OCR vision capacities")
        inputs, valid_rows = make_vision_inputs(
            tile,
            capacity=bucket.max_patch_tokens,
            patch_size=self.patch_size,
            base_grid=self.position_grid,
            image_mean=self.image_mean,
            image_std=self.image_std,
        )
        if isinstance(bucket.session, CraftSession):
            raw_out = bucket.session.run_named(inputs)
            out = next(iter(raw_out.values()))
        else:
            out = bucket.session.forward([inputs[name] for name in bucket.session.input_names])[0]
        if out.ndim == 3:
            out = out[0]
        return out[:valid_rows].to(torch.float16).clone()

    def _run_chunk(
        self,
        session: Any,
        pos_ndim: int,
        embeds: torch.Tensor,
        past_len: int,
        valid_len: int,
    ) -> torch.Tensor:
        seq_len = int(embeds.shape[1])
        pos = torch.arange(past_len, past_len + seq_len, dtype=torch.int32)
        if pos_ndim == 2:
            pos = pos.unsqueeze(0)
        linear_mask = torch.zeros((1, seq_len), dtype=torch.float16)
        linear_mask[:, :valid_len] = 1.0
        inputs = [
            embeds.to(torch.float16),
            pos,
            torch.tensor([past_len], dtype=torch.int32),
            torch.tensor([valid_len], dtype=torch.int32),
            linear_mask,
        ]
        return session.forward(inputs, outputs=("logits",))[0]

    @torch.inference_mode()
    def generate(
        self,
        images: Sequence[Image.Image],
        prompt: str = "Text Recognition:",
        *,
        max_out_len: int = 128,
        sampler: Sampler | None = None,
        stream_callback: Callable[[str], None] | None = None,
    ) -> str:
        if max_out_len == 0:
            return ""
        total_start = time.perf_counter()
        if sampler is not None and hasattr(sampler, "reset"):
            sampler.reset()

        content_parts: list[str] = []
        image_embeds: list[torch.Tensor] = []
        for idx, img in enumerate(images):
            rows, cols, tiles = slice_minicpm_ocr_image(
                img,
                scale_resolution=self.scale_resolution,
                patch_size=self.patch_size,
                max_slice_nums=self.max_slice_nums,
                slice_mode=self.slice_mode,
            )
            content_parts.append(
                format_image_placeholders(
                    rows,
                    cols,
                    tiles,
                    patch_size=self.patch_size,
                    use_image_id=self.use_image_id,
                    image_index=idx,
                )
            )
            content_parts.append("\n")
            for tile in tiles:
                image_embeds.append(self._encode_tile(tile))
        content_parts.append(prompt)
        rendered = (
            "<|im_start|>user\n" + "".join(content_parts) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"]
        prompt_len = int(input_ids.shape[1])
        if prompt_len == 0 or prompt_len >= self.context_length:
            raise ValueError(f"Prompt length {prompt_len} out of context range [1, {self.context_length})")

        embeds = F.embedding(input_ids, self.embedding_weight).to(torch.float16)
        id_list = input_ids[0].tolist()
        cursor = 0
        for feat in image_embeds:
            while cursor < prompt_len and id_list[cursor] != self.image_token_id:
                cursor += 1
            count = int(feat.shape[0])
            if cursor + count > prompt_len or any(
                tid != self.image_token_id for tid in id_list[cursor : cursor + count]
            ):
                raise ValueError("MiniCPM-OCR image placeholder span disagrees with vision output")
            embeds[0, cursor : cursor + count] = feat
            cursor += count

        if isinstance(self.prefill, CraftSession):
            self.prefill.reset_caches()
            self.prefill.bind_shared_caches(self.decode)
        else:
            for name in self._state_names:
                self.prefill.zero_input(name)
            self.prefill.share_caches(self.decode, self._cache_names)

        prefill_start = time.perf_counter()
        logits = None
        for start in range(0, prompt_len, self.prefill_length):
            valid = min(self.prefill_length, prompt_len - start)
            chunk = embeds[:, start : start + valid]
            if valid < self.prefill_length:
                chunk = F.pad(chunk, (0, 0, 0, self.prefill_length - valid))
            logits = self._run_chunk(self.prefill, self.pos_ndim_prefill, chunk, start, valid)
        prefill_seconds = time.perf_counter() - prefill_start

        limit = (
            min(max_out_len, self.context_length - prompt_len) if max_out_len >= 0 else self.context_length - prompt_len
        )
        generated: list[int] = []
        emitted = ""
        context_ids = input_ids
        decode_steps = 0
        decode_start = time.perf_counter()
        for step in range(limit):
            last_logits = logits.reshape(-1, logits.shape[-1])[-1]
            token = int(last_logits.argmax().item()) if sampler is None else int(sampler(last_logits, context_ids))
            if token in self.eos_token_ids:
                break
            generated.append(token)
            if stream_callback is not None:
                text = self.tokenizer.decode(generated, skip_special_tokens=False)
                if text != emitted:
                    stream_callback(text[len(emitted) :])
                    emitted = text
            if step + 1 == limit:
                break
            tok_t = torch.tensor([[token]], dtype=torch.long)
            context_ids = torch.cat([context_ids, tok_t], dim=-1)
            tok_embed = F.embedding(tok_t, self.embedding_weight)
            logits = self._run_chunk(self.decode, self.pos_ndim_decode, tok_embed, prompt_len + step, 1)
            decode_steps += 1
        decode_seconds = time.perf_counter() - decode_start if decode_steps else 0.0
        total_seconds = time.perf_counter() - total_start
        self.last_stats = {
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated),
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": prompt_len / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": decode_steps / decode_seconds if decode_seconds > 0 else 0.0,
            "total_seconds": total_seconds,
        }
        logger.info(
            "Generated %d tokens (prompt=%d, prefill=%.2fs %.2f tok/s, decode=%.2fs %.2f tok/s, total=%.2fs)",
            self.last_stats["generated_tokens"],
            self.last_stats["prompt_tokens"],
            self.last_stats["prefill_seconds"],
            self.last_stats["prefill_tps"],
            self.last_stats["decode_seconds"],
            self.last_stats["decode_tps"],
            self.last_stats["total_seconds"],
        )

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
