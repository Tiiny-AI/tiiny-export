"""Unlimited-SVG Craft runtime: 2048x2048 SAM/CLIP vision encoder + DeepSeek-V2 MoE SVG decoder."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.session import (
    CraftSession,
    install_weight_packages,
    load_session,
    load_tcim,
)


logger = get_logger(__name__)


DEFAULT_PROMPT = "<image> SVG:"
STOP_STR = "<｜end▁of▁sentence｜>"
_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.IGNORECASE | re.DOTALL)


def load_image_rgb(image_path: str | Path) -> Image.Image:
    """Load an image, apply EXIF orientation, and composite transparency onto white."""
    image = ImageOps.exif_transpose(Image.open(image_path))
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def preprocess_image(image: Image.Image, image_size: int = 2048, fill: int = 127) -> np.ndarray:
    """Resize with aspect ratio preserved, center-pad with RGB(fill), and normalize to [1, 3, H, W] FP16."""
    width, height = image.size
    scale = min(image_size / width, image_size / height)
    new_w = max(1, min(image_size, round(width * scale)))
    new_h = max(1, min(image_size, round(height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

    canvas = Image.new("RGB", (image_size, image_size), (fill, fill, fill))
    canvas.paste(resized, ((image_size - new_w) // 2, (image_size - new_h) // 2))

    arr = np.asarray(canvas, dtype=np.float32)
    arr = (arr / 255.0 - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(arr, dtype=np.float16)


def pack_vision_embeddings(
    features: torch.Tensor,
    image_newline: torch.Tensor,
    view_separator: torch.Tensor,
) -> torch.Tensor:
    """Insert per-row ``image_newline`` and trailing ``view_separator`` into ``[1, G*G, H]`` features."""
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError(f"Expected vision features shape [1, N, H], got {tuple(features.shape)}")
    token_count, hidden_size = int(features.shape[1]), int(features.shape[2])
    grid = round(math.sqrt(token_count))
    if grid <= 0 or grid * grid != token_count:
        raise ValueError(f"Vision token count {token_count} is not a square grid")

    feats = features.squeeze(0).to(torch.float16).reshape(grid, grid, hidden_size)
    newline = image_newline.to(torch.float16).reshape(1, 1, hidden_size).expand(grid, 1, hidden_size)
    sep = view_separator.to(torch.float16).reshape(1, hidden_size)
    rows_with_nl = torch.cat([feats, newline], dim=1).reshape(grid * (grid + 1), hidden_size)
    return torch.cat([rows_with_nl, sep], dim=0).unsqueeze(0).contiguous()


def strip_stop_string(text: str) -> str:
    text = text.strip()
    if text.endswith(STOP_STR):
        text = text[: -len(STOP_STR)]
    return text.strip()


def extract_svg(text: str) -> str:
    """Extract the first complete ``<svg ...>...</svg>`` block, or empty string if absent."""
    match = _SVG_RE.search(text)
    return match.group(0) if match else ""


class UnlimitedSVGModel:
    """Load an exported Unlimited-SVG Craft package and run image-to-SVG generation."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        tcim = load_tcim()
        self.model_dir = Path(model_dir).expanduser().resolve()
        model_dir = self.model_dir
        self.config = config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.hidden_size = int(config["hidden_size"])
        self.weight_manager = weight_manager if weight_manager is not None else tcim.runtime.WeightManager(0)
        install_weight_packages(config, model_dir, self.weight_manager, tcim=tcim)

        vision_cfg = config["vision"]
        self.vision_profiles: dict[int, tuple[CraftSession, CraftSession]] = {}
        for profile in vision_cfg["profiles"]:
            size = int(profile["image_size"])
            sam = load_session(
                model_dir / profile["sam_hmm_path"],
                self.weight_manager,
                ports_path=model_dir / profile["sam_ports_path"],
                tcim=tcim,
            )
            clip = load_session(
                model_dir / profile["clip_hmm_path"],
                self.weight_manager,
                ports_path=model_dir / profile["clip_ports_path"],
                tcim=tcim,
            )
            self.vision_profiles[size] = (sam, clip)
        self.default_image_size = int(vision_cfg["image_sizes"][0])

        vision_assets = load_file(str(model_dir / vision_cfg["vision_asset_path"]))
        self.image_newline = vision_assets["image_newline"].to(torch.float16).contiguous()
        sep_key = "view_seperator" if "view_seperator" in vision_assets else "view_separator"
        self.view_separator = vision_assets[sep_key].to(torch.float16).contiguous()

        prefill_ports = model_dir / config["prefill_ports_path"]
        decode_ports = model_dir / config["decode_ports_path"]
        self.prefill = load_session(
            model_dir / config["prefill_path"],
            self.weight_manager,
            ports_path=prefill_ports,
            tcim=tcim,
        )
        self.prefill_length = self.prefill.get_input_shape(0)[1]
        self.decode = load_session(
            model_dir / config["decode_path"],
            self.weight_manager,
            ports_path=decode_ports,
            dummy_all_caches=True,
            tcim=tcim,
        )
        if self.decode.get_input_shape(0)[1] != 1:
            raise ValueError("The decode graph must accept one token")
        self.prefill.bind_shared_caches(self.decode)

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir / config["tokenizer_dir"]), trust_remote_code=True)
        self.embedding_weight = (
            load_file(str(model_dir / config["token_embedding_path"]))["weight"].to(torch.float16).contiguous()
        )
        self.bos_token_id = 0 if self.tokenizer.bos_token_id is None else int(self.tokenizer.bos_token_id)
        eos_id = 1 if self.tokenizer.eos_token_id is None else int(self.tokenizer.eos_token_id)
        self.eos_ids = {eos_id, 1}
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - t0)

    def encode_image(self, image: Image.Image, image_size: int | None = None) -> torch.Tensor:
        size = self.default_image_size if image_size is None else int(image_size)
        if size not in self.vision_profiles:
            raise ValueError(f"Unsupported image_size={size}; available: {sorted(self.vision_profiles)}")
        sam, clip = self.vision_profiles[size]
        pixel_values = preprocess_image(image, image_size=size)
        sam_features = sam.forward([pixel_values])[0]
        clip_features = clip.forward([sam_features])[0]
        feats_t = torch.from_numpy(np.asarray(clip_features))
        return pack_vision_embeddings(feats_t, self.image_newline, self.view_separator)

    def _build_prompt_embeddings(self, prompt: str, vision_embeds: torch.Tensor) -> torch.Tensor:
        text = prompt.strip()
        if "<image>" not in text:
            raise ValueError("Prompt must contain '<image>' placeholder")
        prefix, suffix = text.split("<image>", 1)

        prefix_ids = [self.bos_token_id]
        if prefix:
            prefix_ids.extend(self.tokenizer.encode(prefix, add_special_tokens=False))
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False) if suffix else []

        parts: list[torch.Tensor] = [
            F.embedding(torch.tensor([prefix_ids], dtype=torch.long), self.embedding_weight),
            vision_embeds,
        ]
        if suffix_ids:
            parts.append(F.embedding(torch.tensor([suffix_ids], dtype=torch.long), self.embedding_weight))
        return torch.cat(parts, dim=1).to(torch.float16).contiguous()

    @torch.inference_mode()
    def generate(
        self,
        image_path: str | Path,
        prompt: str = DEFAULT_PROMPT,
        *,
        image_size: int | None = None,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
    ) -> tuple[str, str, dict]:
        """Run vision encoding, chunked prefill, and one-token decode.

        Returns ``(svg_or_raw, raw_text, stats)``.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        total_start = time.perf_counter()
        vision_start = time.perf_counter()
        image = load_image_rgb(image_path)
        vision_embeds = self.encode_image(image, image_size=image_size)
        vision_seconds = time.perf_counter() - vision_start

        embeddings = self._build_prompt_embeddings(prompt, vision_embeds)
        input_length = int(embeddings.shape[1])
        if not 0 < input_length < self.context_length:
            raise ValueError(f"Prompt length {input_length} must be in 1..{self.context_length - 1}")
        max_new_tokens = min(max_new_tokens, self.context_length - input_length)

        prefill_start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            chunk = F.pad(chunk, (0, 0, 0, self.prefill_length - current_length))
            logits = self.prefill.forward(
                [
                    chunk,
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                ]
            )[0]
        prefill_seconds = time.perf_counter() - prefill_start

        sampler = Sampler(temperature=temperature, top_k=top_k, top_p=top_p) if temperature > 0.0 else None

        def _pick_token(raw_logits) -> int:
            vec = torch.from_numpy(np.asarray(raw_logits)).reshape(-1)
            if sampler is not None:
                return int(sampler.sample(vec.unsqueeze(0)))
            return int(torch.argmax(vec).item())

        generated: list[int] = []
        decode_steps = 0
        decode_start = time.perf_counter()
        next_token = _pick_token(logits)
        while len(generated) < max_new_tokens and next_token not in self.eos_ids:
            generated.append(next_token)
            if len(generated) == max_new_tokens:
                break
            token_embed = F.embedding(torch.tensor([[next_token]], dtype=torch.long), self.embedding_weight)
            logits = self.decode.forward(
                [
                    token_embed,
                    np.array([input_length + len(generated) - 1], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                ]
            )[0]
            decode_steps += 1
            next_token = _pick_token(logits)
        decode_seconds = time.perf_counter() - decode_start

        raw_text = strip_stop_string(self.tokenizer.decode(generated, skip_special_tokens=False))
        svg = extract_svg(raw_text)
        total_seconds = time.perf_counter() - total_start
        stats = {
            "prompt_tokens": input_length,
            "generated_tokens": len(generated),
            "has_svg": bool(svg),
            "vision_seconds": vision_seconds,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": decode_steps / decode_seconds if decode_seconds > 0 else 0.0,
            "total_seconds": total_seconds,
        }
        return svg or raw_text, raw_text, stats
