"""Package-local Qwen3-VL image preprocessing and bucket handling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor


@dataclass(frozen=True)
class ImageBucket:
    width: int
    height: int
    patch_size: int
    merge_size: int
    max_patch_tokens: int
    max_image_tokens: int
    max_grid_hw: int
    num_grid_per_side: int

    @classmethod
    def from_config(cls, info: dict[str, Any], *, patch_size: int = 16, merge_size: int = 2) -> "ImageBucket":
        max_patch_tokens = int(info.get("max_patch_tokens") or info.get("patch_capacity") or 2304)
        max_image_tokens = int(info.get("max_image_tokens") or (max_patch_tokens // (merge_size * merge_size)))
        default_side = max(1, int(max_patch_tokens**0.5) // merge_size * merge_size)
        width = int(info.get("image_width") or default_side * patch_size)
        height = int(info.get("image_height") or default_side * patch_size)
        max_grid_hw = int(info.get("max_grid_hw") or max(width, height) // patch_size)
        return cls(
            width=width,
            height=height,
            patch_size=patch_size,
            merge_size=merge_size,
            max_patch_tokens=max_patch_tokens,
            max_image_tokens=max_image_tokens,
            max_grid_hw=max_grid_hw,
            num_grid_per_side=int(info.get("num_grid_per_side", 48)),
        )

    @property
    def grid_h(self) -> int:
        return self.height // self.patch_size

    @property
    def grid_w(self) -> int:
        return self.width // self.patch_size


@dataclass(frozen=True)
class LogicalImage:
    """An image resized proportionally before it is padded into a bucket."""

    resized_image: Image.Image
    canvas: Image.Image
    bucket: ImageBucket
    grid_h: int
    grid_w: int
    pixel_values: torch.Tensor

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (1, self.grid_h, self.grid_w)

    @property
    def image_tokens(self) -> int:
        return (self.grid_h // self.bucket.merge_size) * (self.grid_w // self.bucket.merge_size)


class Qwen3VLImageProcessor:
    """Load package assets and produce logical/padded image representations."""

    def __init__(self, package_path: str | Path, config: dict[str, Any]):
        self.package_path = Path(package_path).expanduser().resolve()
        hf_model_path = self.package_path / config["hf_model_path"]
        if not hf_model_path.is_dir():
            raise FileNotFoundError(f"Embedded processor directory does not exist: {hf_model_path}")

        self.processor = AutoProcessor.from_pretrained(hf_model_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "right"
        self.image_processor = self.processor.image_processor
        self.patch_size = int(getattr(self.image_processor, "patch_size", 16))
        self.merge_size = int(getattr(self.image_processor, "merge_size", 2))

        self.buckets = tuple(
            ImageBucket.from_config(
                info,
                patch_size=self.patch_size,
                merge_size=self.merge_size,
            )
            for info in config["models"]
        )
        if not self.buckets:
            raise ValueError("Package config does not define any Vision buckets")

    def select_bucket(self, image: Image.Image) -> ImageBucket:
        """Select a fixed bucket by area, preferring the larger bucket on ties."""
        image_area = max(1, image.width * image.height)
        return min(
            self.buckets,
            key=lambda bucket: (
                abs(math.log(image_area) - math.log(bucket.width * bucket.height)),
                -bucket.width * bucket.height,
            ),
        )

    def decode(self, token_ids: list[int], skip_special_token: bool = True) -> str:
        """Decode token ids using the interface expected by shared stream helpers."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_token)

    def _fit_dimensions(self, image: Image.Image, bucket: ImageBucket) -> tuple[int, int]:
        unit = self.patch_size * self.merge_size
        if image.width <= 0 or image.height <= 0:
            raise ValueError(f"Invalid image size: {image.size}")

        image_ratio = image.width / image.height
        bucket_ratio = bucket.width / bucket.height
        if image_ratio >= bucket_ratio:
            resized_width = bucket.width
            resized_height = int(resized_width / image_ratio) // unit * unit
        else:
            resized_height = bucket.height
            resized_width = int(resized_height * image_ratio) // unit * unit

        resized_width = max(unit, min(bucket.width, resized_width))
        resized_height = max(unit, min(bucket.height, resized_height))
        if resized_width % unit or resized_height % unit:
            raise AssertionError("Proportional dimensions must be merge-aligned")
        return resized_width, resized_height

    def _padding_color(self) -> tuple[int, int, int]:
        mean = getattr(self.image_processor, "image_mean", [0.5, 0.5, 0.5])
        if isinstance(mean, (int, float)):
            mean = [float(mean)] * 3
        values = [max(0, min(255, int(round(float(channel) * 255)))) for channel in mean[:3]]
        return tuple(values)  # type: ignore[return-value]

    def _patchify_canvas(self, canvas: Image.Image) -> torch.Tensor:
        result = self.image_processor(
            images=[canvas],
            do_resize=False,
            return_tensors="pt",
        )
        pixel_values = result["pixel_values"]
        if pixel_values.ndim == 3 and pixel_values.shape[0] == 1:
            pixel_values = pixel_values.squeeze(0)
        if pixel_values.ndim != 2:
            raise ValueError(f"Expected one image to produce [patches, dim], got {tuple(pixel_values.shape)}")
        return pixel_values.to(dtype=torch.float16).contiguous()

    def prepare_image(self, image: Image.Image, bucket: ImageBucket | None = None) -> LogicalImage:
        image = image.convert("RGB")
        bucket = self.select_bucket(image) if bucket is None else bucket
        resized_width, resized_height = self._fit_dimensions(image, bucket)
        resized_image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)

        # Right/bottom padding keeps all valid merge blocks at the beginning of
        # each merge row and makes compact output indices deterministic.
        canvas = Image.new("RGB", (bucket.width, bucket.height), self._padding_color())
        canvas.paste(resized_image, (0, 0))
        pixel_values = self._patchify_canvas(canvas)

        expected_patches = bucket.grid_h * bucket.grid_w
        if pixel_values.shape[0] != expected_patches:
            raise ValueError(
                f"Processor produced {pixel_values.shape[0]} patches for bucket {bucket.width}x{bucket.height}; "
                f"expected {expected_patches}"
            )
        return LogicalImage(
            resized_image=resized_image,
            canvas=canvas,
            bucket=bucket,
            grid_h=resized_height // self.patch_size,
            grid_w=resized_width // self.patch_size,
            pixel_values=pixel_values,
        )

    def prepare_text_inputs(
        self,
        messages: list[dict[str, Any]],
        logical_images: list[LogicalImage],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tokenize a prompt using logical (unpadded) image grids."""
        template_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": False,
        }
        if tools:
            template_kwargs["tools"] = tools
        if enable_thinking is not None:
            template_kwargs["enable_thinking"] = enable_thinking
        text = self.processor.apply_chat_template(messages, **template_kwargs)
        images = [item.resized_image for item in logical_images]
        if images:
            encoded = self.processor(
                text=text,
                images=images,
                do_resize=False,
                padding=True,
                return_tensors="pt",
            )
        else:
            encoded = self.processor(text=text, padding=True, return_tensors="pt")

        if images:
            expected_grid = torch.tensor([item.grid_thw for item in logical_images], dtype=torch.long)
            actual_grid = torch.as_tensor(encoded.get("image_grid_thw"), dtype=torch.long)
            if actual_grid.shape != expected_grid.shape or not torch.equal(actual_grid, expected_grid):
                raise ValueError(
                    f"Processor changed logical image grids: expected {expected_grid.tolist()}, "
                    f"got {actual_grid.tolist()}"
                )
        return dict(encoded)
