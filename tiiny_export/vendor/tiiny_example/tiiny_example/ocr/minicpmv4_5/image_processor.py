"""MiniCPM-V 4.5 image and prompt preprocessing for Tiiny packages."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import Qwen2TokenizerFast


@dataclass(frozen=True)
class VisionTile:
    """One source or sliced image represented inside the exported tile canvas."""

    image: Image.Image
    grid_h: int
    grid_w: int


@dataclass(frozen=True)
class ProcessedImage:
    """Image tiles and the slice layout used to build image placeholders."""

    original_size: tuple[int, int]
    tiles: tuple[VisionTile, ...]
    slice_grid: tuple[int, int] | None


@dataclass(frozen=True)
class PreparedPrompt:
    """Tokenized prompt together with image spans and their corresponding tiles."""

    input_ids: torch.Tensor
    images: tuple[ProcessedImage, ...]
    image_spans: tuple[tuple[int, int], ...]


class MiniCPMV4_5ImageProcessor:
    """Replicate MiniCPM's slicing contract without depending on remote code.

    The exported Vision HMM accepts one fixed 448x448 tile.  The original
    processor still decides how a source image is split; each resulting tile is
    padded on the bottom and right before it is sent to the HMM.
    """

    def __init__(self, model_dir: str | Path, config: dict[str, Any]):
        self.model_dir = Path(model_dir).expanduser().resolve()
        hf_model_path = self.model_dir / config["hf_model_path"]
        if not hf_model_path.is_dir():
            raise FileNotFoundError(f"Embedded MiniCPM assets do not exist: {hf_model_path}")

        preprocessor_path = hf_model_path / "preprocessor_config.json"
        if not preprocessor_path.is_file():
            raise FileNotFoundError(f"MiniCPM preprocessor config not found: {preprocessor_path}")
        with preprocessor_path.open("r", encoding="utf-8") as file:
            preprocessor_config = json.load(file)

        # MiniCPM's fast tokenizer inherits Qwen2TokenizerFast.  Loading the
        # base class avoids requiring the remote tokenization Python file in a
        # package produced by tiiny-export.
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(hf_model_path))
        self.tokenizer.padding_side = "right"

        self.max_slice_nums = int(preprocessor_config.get("max_slice_nums", 9))
        self.scale_resolution = int(preprocessor_config.get("scale_resolution", 448))
        self.patch_size = int(preprocessor_config.get("patch_size", config.get("vision_patch_size", 14)))
        self.use_image_id = bool(preprocessor_config.get("use_image_id", False))
        self.slice_mode = bool(preprocessor_config.get("slice_mode", True))
        configured_image_token_num = int(config.get("image_token_num", 64))
        processor_image_feature_size = preprocessor_config.get("image_feature_size")
        if processor_image_feature_size is not None and int(processor_image_feature_size) != configured_image_token_num:
            raise ValueError(
                "MiniCPM image token count differs between package config and "
                f"preprocessor config: {configured_image_token_num} != {processor_image_feature_size}"
            )
        self.image_feature_size = configured_image_token_num
        self.mean = np.asarray(preprocessor_config.get("norm_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.std = np.asarray(preprocessor_config.get("norm_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError("MiniCPM normalization mean/std must each contain three values")
        if np.any(self.std == 0):
            raise ValueError("MiniCPM normalization std must not contain zero")

        self.unk_token = str(preprocessor_config.get("unk", "<unk>"))
        self.im_start_token = str(preprocessor_config.get("im_start", "<image>"))
        self.im_end_token = str(preprocessor_config.get("im_end", "</image>"))
        self.slice_start_token = str(preprocessor_config.get("slice_start", "<slice>"))
        self.slice_end_token = str(preprocessor_config.get("slice_end", "</slice>"))
        self.im_id_start_token = str(preprocessor_config.get("im_id_start", "<image_id>"))
        self.im_id_end_token = str(preprocessor_config.get("im_id_end", "</image_id>"))

        models = config.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError("MiniCPM package config must contain a non-empty 'models' list")

        max_size = config.get("resampler_max_size", [32, 32])
        configured_grid_h, configured_grid_w = (int(value) for value in max_size)
        if configured_grid_h <= 0 or configured_grid_w <= 0:
            raise ValueError(f"Invalid exported Resampler grid: {max_size!r}")

        first_info = models[0]
        if not isinstance(first_info, dict):
            raise ValueError("Every MiniCPM Vision model entry must be an object")
        first_height = first_info.get("vision_input_height")
        first_width = first_info.get("vision_input_width")
        if first_height is None:
            first_height = configured_grid_h * self.patch_size
        if first_width is None:
            first_width = configured_grid_w * self.patch_size
        self.input_height = int(first_height)
        self.input_width = int(first_width)
        if self.input_height <= 0 or self.input_width <= 0:
            raise ValueError(f"Invalid exported Vision tile canvas: {self.input_width}x{self.input_height}")
        if self.input_height % self.patch_size or self.input_width % self.patch_size:
            raise ValueError(
                "Vision HMM tile canvas must be divisible by patch size: "
                f"{self.input_width}x{self.input_height}, patch_size={self.patch_size}"
            )

        self.max_grid_h = self.input_height // self.patch_size
        self.max_grid_w = self.input_width // self.patch_size
        if (self.max_grid_h, self.max_grid_w) != (configured_grid_h, configured_grid_w):
            raise ValueError(
                "Vision HMM tile canvas does not match resampler_max_size: "
                f"{(self.max_grid_h, self.max_grid_w)} != {(configured_grid_h, configured_grid_w)}"
            )
        if self.max_grid_h != 32 or self.max_grid_w != 32:
            raise ValueError(
                "The current MiniCPM Vision HMM contract requires a 32x32 tile grid, "
                f"got {(self.max_grid_h, self.max_grid_w)}"
            )

        expected_patch_tokens = self.max_grid_h * self.max_grid_w
        for index, model_info in enumerate(models):
            if not isinstance(model_info, dict):
                raise ValueError(f"MiniCPM Vision model entry {index} must be an object")
            entry_height = int(model_info.get("vision_input_height", self.input_height))
            entry_width = int(model_info.get("vision_input_width", self.input_width))
            if (entry_height, entry_width) != (self.input_height, self.input_width):
                raise ValueError(
                    "All MiniCPM Vision entries must use one fixed tile canvas: "
                    f"entry {index} has {entry_width}x{entry_height}, expected "
                    f"{self.input_width}x{self.input_height}"
                )
            entry_patch_size = int(model_info.get("patch_size", self.patch_size))
            if entry_patch_size != self.patch_size:
                raise ValueError(f"Vision entry {index} patch_size={entry_patch_size} does not match {self.patch_size}")
            entry_patch_tokens = int(model_info.get("max_patch_tokens", expected_patch_tokens))
            if entry_patch_tokens != expected_patch_tokens:
                raise ValueError(
                    f"Vision entry {index} max_patch_tokens={entry_patch_tokens} does not match {expected_patch_tokens}"
                )
            entry_image_tokens = int(model_info.get("max_image_tokens", self.image_feature_size))
            if entry_image_tokens != self.image_feature_size:
                raise ValueError(
                    f"Vision entry {index} max_image_tokens={entry_image_tokens} does not "
                    f"match {self.image_feature_size}"
                )
            entry_query_num = int(model_info.get("query_num", self.image_feature_size))
            if entry_query_num != self.image_feature_size:
                raise ValueError(
                    f"Vision entry {index} query_num={entry_query_num} does not match {self.image_feature_size}"
                )

        vision_image_size = int(config.get("vision_image_size", 980))
        if vision_image_size <= 0 or vision_image_size % self.patch_size:
            raise ValueError(
                "Vision image_size must be positive and divisible by patch size: "
                f"{vision_image_size}, patch_size={self.patch_size}"
            )
        self.base_grid = vision_image_size // self.patch_size
        if self.base_grid <= 0:
            raise ValueError(f"Invalid Vision image size: {vision_image_size}")

        self.unk_id = self._token_id(self.unk_token)
        self.im_start_id = self._token_id(self.im_start_token)
        self.im_end_id = self._token_id(self.im_end_token)
        self.slice_start_id = self._token_id(self.slice_start_token)
        self.slice_end_id = self._token_id(self.slice_end_token)

    def _token_id(self, token: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None:
            raise ValueError(f"Tokenizer does not define MiniCPM token {token!r}")
        return int(token_id)

    def decode(self, token_ids: list[int], skip_special_token: bool = True) -> str:
        """Decode token ids using the shared streaming helper interface."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_token)

    @staticmethod
    def _to_pil_image(image: Image.Image | str | Path) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        path = Path(image).expanduser()
        with Image.open(path) as opened:
            return opened.convert("RGB")

    def ensure_divide(self, length: int, patch_size: int) -> int:
        return max(round(length / patch_size) * patch_size, patch_size)

    def find_best_resize(
        self,
        original_size: tuple[int, int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]:
        width, height = original_size
        if (width * height > scale_resolution * scale_resolution) or allow_upscale:
            ratio = width / height
            height = int(scale_resolution / math.sqrt(ratio))
            width = int(height * ratio)
        return (
            self.ensure_divide(width, patch_size),
            self.ensure_divide(height, patch_size),
        )

    def get_refine_size(
        self,
        original_size: tuple[int, int],
        grid: tuple[int, int],
        scale_resolution: int,
        patch_size: int,
        allow_upscale: bool = False,
    ) -> tuple[int, int]:
        width, height = original_size
        grid_x, grid_y = grid
        refine_width = self.ensure_divide(width, grid_x)
        refine_height = self.ensure_divide(height, grid_y)
        grid_width = refine_width / grid_x
        grid_height = refine_height / grid_y
        best_grid_size = self.find_best_resize(
            (int(grid_width), int(grid_height)),
            scale_resolution,
            patch_size,
            allow_upscale=allow_upscale,
        )
        return best_grid_size[0] * grid_x, best_grid_size[1] * grid_y

    def split_to_patches(self, image: Image.Image, grid: tuple[int, int]) -> list[list[Image.Image]]:
        patches: list[list[Image.Image]] = []
        width, height = image.size
        grid_x = int(width / grid[0])
        grid_y = int(height / grid[1])
        for top in range(0, height, grid_y):
            row: list[Image.Image] = []
            for left in range(0, width, grid_x):
                row.append(image.crop((left, top, left + grid_x, top + grid_y)))
            patches.append(row)
        return patches

    def get_sliced_grid(
        self,
        image_size: tuple[int, int],
        max_slice_nums: int,
    ) -> tuple[int, int] | None:
        original_width, original_height = image_size
        log_ratio = math.log(original_width / original_height)
        ratio = original_width * original_height / (self.scale_resolution * self.scale_resolution)
        multiple = min(math.ceil(ratio), max_slice_nums)
        if multiple <= 1:
            return None

        candidate_grids: list[tuple[int, int]] = []
        for count in (multiple - 1, multiple, multiple + 1):
            if count == 1 or count > max_slice_nums:
                continue
            for divisor in range(1, count + 1):
                if count % divisor == 0:
                    candidate_grids.append((divisor, count // divisor))

        best_grid = (1, 1)
        min_error = float("inf")
        for grid in candidate_grids:
            error = abs(log_ratio - math.log(grid[0] / grid[1]))
            if error < min_error:
                best_grid = grid
                min_error = error
        return best_grid

    def get_sliced_images(
        self,
        image: Image.Image,
    ) -> tuple[Image.Image, list[list[Image.Image]], tuple[int, int] | None]:
        if not self.slice_mode:
            best_size = self.find_best_resize(
                image.size,
                self.scale_resolution,
                self.patch_size,
                allow_upscale=True,
            )
            return image.resize(best_size, resample=Image.Resampling.BICUBIC), [], None

        sliced_grid = self.get_sliced_grid(image.size, self.max_slice_nums)
        if sliced_grid is None:
            best_size = self.find_best_resize(
                image.size,
                self.scale_resolution,
                self.patch_size,
                allow_upscale=True,
            )
            return image.resize(best_size, resample=Image.Resampling.BICUBIC), [], None

        best_resize = self.find_best_resize(
            image.size,
            self.scale_resolution,
            self.patch_size,
        )
        source_image = image.resize(best_resize, resample=Image.Resampling.BICUBIC)
        refine_size = self.get_refine_size(
            image.size,
            sliced_grid,
            self.scale_resolution,
            self.patch_size,
            allow_upscale=True,
        )
        refine_image = image.resize(refine_size, resample=Image.Resampling.BICUBIC)
        return source_image, self.split_to_patches(refine_image, sliced_grid), sliced_grid

    def _fit_tile_to_canvas(self, image: Image.Image) -> Image.Image:
        """Fit exceptional aspect-ratio tiles into the exported 32x32 canvas."""
        width, height = image.size
        if width <= self.input_width and height <= self.input_height:
            return image

        scale = min(self.input_width / width, self.input_height / height)
        new_width = max(self.patch_size, int(width * scale) // self.patch_size * self.patch_size)
        new_height = max(self.patch_size, int(height * scale) // self.patch_size * self.patch_size)
        new_width = min(self.input_width, new_width)
        new_height = min(self.input_height, new_height)
        return image.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)

    def prepare_image(self, image: Image.Image | str | Path) -> ProcessedImage:
        image = self._to_pil_image(image)
        source_image, patches, sliced_grid = self.get_sliced_images(image)
        tile_images = [source_image]
        tile_images.extend(patch for row in patches for patch in row)
        tiles: list[VisionTile] = []
        for tile_image in tile_images:
            tile_image = self._fit_tile_to_canvas(tile_image)
            grid_h = tile_image.height // self.patch_size
            grid_w = tile_image.width // self.patch_size
            if grid_h > self.max_grid_h or grid_w > self.max_grid_w:
                raise ValueError(
                    f"MiniCPM tile grid {(grid_h, grid_w)} exceeds exported grid {(self.max_grid_h, self.max_grid_w)}"
                )
            tiles.append(VisionTile(tile_image, grid_h, grid_w))
        return ProcessedImage(
            original_size=image.size,
            tiles=tuple(tiles),
            slice_grid=sliced_grid,
        )

    def build_vision_inputs(self, tile: VisionTile) -> dict[str, torch.Tensor]:
        """Convert one variable-size processor tile to the fixed HMM contract."""
        image = tile.image
        if image.size != (
            tile.grid_w * self.patch_size,
            tile.grid_h * self.patch_size,
        ):
            raise ValueError(f"Tile dimensions are not patch-aligned: {image.size}")
        if tile.grid_h > self.max_grid_h or tile.grid_w > self.max_grid_w:
            raise ValueError(f"Tile grid {(tile.grid_h, tile.grid_w)} exceeds {(self.max_grid_h, self.max_grid_w)}")

        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
        mean = torch.from_numpy(self.mean).view(3, 1, 1)
        std = torch.from_numpy(self.std).view(3, 1, 1)
        pixels = (pixels - mean) / std
        if not torch.isfinite(pixels).all():
            raise ValueError("MiniCPM normalized Vision tile contains non-finite values")

        # The Vision HMM is exported with an FP16 fixed tile contract. Keep
        # normalization in FP32, then cast the complete canvas at the boundary.
        canvas = torch.zeros(
            (3, self.input_height, self.input_width),
            dtype=torch.float16,
        )
        canvas[:, : image.height, : image.width] = pixels.to(dtype=canvas.dtype)

        position_ids = torch.zeros(
            (1, self.max_grid_h * self.max_grid_w),
            dtype=torch.int32,
        )
        boundaries = torch.arange(
            1.0 / self.base_grid,
            1.0,
            1.0 / self.base_grid,
            dtype=torch.float32,
        )
        fractional_h = torch.arange(0, 1 - 1e-6, 1.0 / tile.grid_h)
        fractional_w = torch.arange(0, 1 - 1e-6, 1.0 / tile.grid_w)
        bucket_h = torch.bucketize(fractional_h, boundaries, right=True)
        bucket_w = torch.bucketize(fractional_w, boundaries, right=True)
        valid_position_ids = (bucket_h[:, None] * self.base_grid + bucket_w).flatten()
        for row in range(tile.grid_h):
            start = row * self.max_grid_w
            position_ids[0, start : start + tile.grid_w] = valid_position_ids[
                row * tile.grid_w : (row + 1) * tile.grid_w
            ]

        # The exporter consumes an additive key-padding mask rather than a
        # bool mask: valid patches are zero and padding patches are finfo.min.
        # MaskedAdd adds this value twice and clamps to the target dtype range.
        patch_attention_mask = torch.full(
            (1, self.max_grid_h, self.max_grid_w),
            torch.finfo(torch.float16).min,
            dtype=torch.float16,
        )
        patch_attention_mask[:, : tile.grid_h, : tile.grid_w] = 0
        if not torch.isfinite(patch_attention_mask).all():
            raise ValueError("MiniCPM Vision patch mask contains non-finite values")
        return {
            "pixel_values": canvas.unsqueeze(0).contiguous(),
            "position_ids": position_ids.contiguous(),
            "patch_attention_mask": patch_attention_mask.contiguous(),
        }

    def _image_placeholder(self, processed: ProcessedImage, image_index: int) -> str:
        pieces: list[str] = []
        if self.use_image_id:
            pieces.append(f"{self.im_id_start_token}{image_index}{self.im_id_end_token}")
        pieces.append(f"{self.im_start_token}{self.unk_token * self.image_feature_size}{self.im_end_token}")
        if processed.slice_grid is not None:
            grid_x, grid_y = processed.slice_grid
            slice_placeholder = (
                f"{self.slice_start_token}{self.unk_token * self.image_feature_size}{self.slice_end_token}"
            )
            pieces.append("\n".join(slice_placeholder * grid_x for _ in range(grid_y)))
        return "".join(pieces)

    def _normalise_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], tuple[ProcessedImage, ...]]:
        normalised: list[dict[str, Any]] = []
        processed_images: list[ProcessedImage] = []
        for message in messages:
            copied = dict(message)
            content = message.get("content", "")
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, (Image.Image, Path)):
                        processed = self.prepare_image(item)
                        processed_images.append(processed)
                        parts.append(self._image_placeholder(processed, len(processed_images) - 1))
                        continue
                    if isinstance(item, str):
                        parts.append(item)
                        continue
                    if not isinstance(item, dict):
                        parts.append(str(item))
                        continue
                    item_type = item.get("type")
                    if item_type == "image":
                        image = item.get("image", item.get("path"))
                        if image is None:
                            raise ValueError("Image content must provide an 'image' or 'path' value")
                        processed = self.prepare_image(image)
                        processed_images.append(processed)
                        parts.append(self._image_placeholder(processed, len(processed_images) - 1))
                    elif item_type == "text":
                        parts.append(str(item.get("text", "")))
                    else:
                        raise ValueError(f"Unsupported MiniCPM message content type: {item_type!r}")
                copied["content"] = "\n".join(parts)
            elif isinstance(content, (Image.Image, str, Path)) and not isinstance(content, str):
                processed = self.prepare_image(content)
                processed_images.append(processed)
                copied["content"] = self._image_placeholder(processed, len(processed_images) - 1)
            else:
                copied["content"] = str(content)
            normalised.append(copied)
        return normalised, tuple(processed_images)

    def _find_image_spans(self, input_ids: torch.Tensor) -> tuple[tuple[int, int], ...]:
        ids = input_ids.reshape(-1).tolist()
        spans: list[tuple[int, int]] = []
        feature_ids = [self.unk_id] * self.image_feature_size
        index = 0
        while index < len(ids):
            if ids[index] == self.im_start_id:
                end_id = self.im_end_id
            elif ids[index] == self.slice_start_id:
                end_id = self.slice_end_id
            else:
                index += 1
                continue
            feature_start = index + 1
            feature_end = feature_start + self.image_feature_size
            if ids[feature_start:feature_end] == feature_ids and feature_end < len(ids) and ids[feature_end] == end_id:
                spans.append((feature_start, feature_end))
                index = feature_end + 1
            else:
                # Treat literal marker text as ordinary conversation content.
                index += 1
        return tuple(spans)

    def prepare_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool = False,
    ) -> PreparedPrompt:
        normalised, images = self._normalise_messages(messages)
        template_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": False,
            "enable_thinking": enable_thinking,
        }
        text = self.tokenizer.apply_chat_template(normalised, **template_kwargs)
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(dtype=torch.long)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Only batch size 1 is supported, got {tuple(input_ids.shape)}")

        spans = self._find_image_spans(input_ids[0])
        expected_spans = sum(len(image.tiles) for image in images)
        if len(spans) != expected_spans:
            raise ValueError(
                f"Found {len(spans)} MiniCPM image spans but preprocessing produced {expected_spans} tiles"
            )
        for span in spans:
            if span[1] - span[0] != self.image_feature_size:
                raise ValueError(f"Expected {self.image_feature_size} image tokens per span, got {span[1] - span[0]}")
        return PreparedPrompt(input_ids=input_ids, images=images, image_spans=spans)


# Short alias used by callers that mirror the native processor naming.
MiniCPMV4_5Processor = MiniCPMV4_5ImageProcessor
