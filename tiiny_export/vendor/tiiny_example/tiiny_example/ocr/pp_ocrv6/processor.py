import math
import os
from dataclasses import dataclass
from typing import Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PPOCRv6PreprocessResult:
    pixel_values: np.ndarray
    bucket_width: int
    resized_width: int
    original_size: Tuple[int, int]


class PPOCRv6RuntimePreprocessor:
    def __init__(self, image_height: int, width_buckets: Sequence[int]):
        self.image_height = int(image_height)
        self.width_buckets = sorted(int(width) for width in width_buckets)
        if not self.width_buckets:
            raise ValueError("width_buckets must not be empty")

    def __call__(self, image) -> PPOCRv6PreprocessResult:
        image = self.decode_image(image)
        h, w = image.shape[:2]
        raw_resized_width = max(1, int(math.ceil(self.image_height * w / float(h))))
        bucket_width = self.select_bucket(raw_resized_width)
        resized_width = min(raw_resized_width, bucket_width)

        resized_image = cv2.resize(image, (resized_width, self.image_height))
        resized_image = resized_image.astype("float32")
        resized_image = resized_image.transpose((2, 0, 1)) / 255.0
        resized_image -= 0.5
        resized_image /= 0.5

        pixel_values = np.zeros((3, self.image_height, bucket_width), dtype=np.float32)
        pixel_values[:, :, :resized_width] = resized_image
        pixel_values = np.expand_dims(pixel_values, axis=0).astype(np.float32, copy=False)

        return PPOCRv6PreprocessResult(
            pixel_values=pixel_values,
            bucket_width=bucket_width,
            resized_width=resized_width,
            original_size=(int(h), int(w)),
        )

    def decode_image(self, image) -> np.ndarray:
        if isinstance(image, (str, os.PathLike)):
            image = Image.open(image).convert("RGB")
            image = np.asarray(image)
        elif isinstance(image, Image.Image):
            image = np.asarray(image.convert("RGB"))
        elif isinstance(image, np.ndarray):
            image = self.convert_array_to_rgb(image)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        self.validate_image(image)
        return np.ascontiguousarray(image)

    def convert_array_to_rgb(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim == 2:
            return np.stack([image, image, image], axis=-1)
        if image.ndim != 3:
            raise ValueError(f"Expected image with 2 or 3 dimensions, got shape {tuple(image.shape)}")
        if image.shape[2] == 1:
            return np.repeat(image, 3, axis=2)
        if image.shape[2] == 3:
            return image
        if image.shape[2] == 4:
            return np.asarray(Image.fromarray(image).convert("RGB"))
        raise ValueError(f"Expected image with 1, 3, or 4 channels, got shape {tuple(image.shape)}")

    def validate_image(self, image: np.ndarray) -> None:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Text recognition expects RGB image shape HxWx3, got {tuple(image.shape)}")
        h, w = int(image.shape[0]), int(image.shape[1])
        if h <= 0 or w <= 0 or image.size == 0:
            raise ValueError(f"Text recognition requires positive height and width, got {tuple(image.shape)}")

    def select_bucket(self, resized_width: int) -> int:
        min_bucket = self.width_buckets[0]
        max_bucket = self.width_buckets[-1]
        desired_width = max(min_bucket, int(resized_width))
        for bucket_width in self.width_buckets:
            if bucket_width >= desired_width:
                return bucket_width
        raise ValueError(f"Image requires width {resized_width}, but largest compiled bucket is {max_bucket}")


class PPOCRv6CTCDecoder:
    def __init__(self, character_list, blank_id: int = 0):
        self.character_list = list(character_list)
        self.blank_id = int(blank_id)
        if not self.character_list:
            raise ValueError("character_list must not be empty")
        if self.blank_id != 0:
            raise ValueError("PP-OCRv6 runtime expects blank_id 0")

    def greedy_decode(self, probs: np.ndarray) -> tuple[str, float]:
        return self.greedy_decode_batch(probs)[0]

    def greedy_decode_batch(self, probs: np.ndarray) -> list[tuple[str, float]]:
        probs = self.normalize_probs(probs)
        self.ensure_vocab_size(probs.shape[-1])

        text_indices = probs.argmax(axis=-1)
        text_probs = probs.max(axis=-1)
        return [self.decode_one(text_index, text_prob) for text_index, text_prob in zip(text_indices, text_probs)]

    def decode_one(self, text_index: np.ndarray, text_prob: np.ndarray) -> tuple[str, float]:
        selection = np.ones(len(text_index), dtype=bool)
        selection[1:] = text_index[1:] != text_index[:-1]
        selection &= text_index != self.blank_id

        selected_index = text_index[selection]
        selected_prob = text_prob[selection]
        text = "".join(self.character_list[int(text_id)] for text_id in selected_index)
        score = float(np.mean(selected_prob)) if len(selected_prob) else 0.0
        return text, score

    def normalize_probs(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs)
        if probs.ndim == 2:
            probs = probs[np.newaxis, ...]
        if probs.ndim != 3:
            raise ValueError(f"Expected CTC probs with shape T x V or B x T x V, got {tuple(probs.shape)}")
        return probs

    def ensure_vocab_size(self, vocab_size: int) -> None:
        if vocab_size == len(self.character_list):
            return
        if self.character_list[0] != "blank" and vocab_size == len(self.character_list) + 1:
            self.character_list = ["blank"] + self.character_list
            return
        raise ValueError(f"CTC vocab size {vocab_size} does not match character list size {len(self.character_list)}")
