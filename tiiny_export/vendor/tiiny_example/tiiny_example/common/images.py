from __future__ import annotations

import logging
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from PIL import Image


def scale_image_to_available_sizes(
    image: Image.Image,
    size_candidates: Iterable[Tuple[int, int]],
    logger=None,
) -> Image.Image:
    """Resize image to the best matching size among available model input sizes."""
    candidates = list(size_candidates)
    if not candidates:
        return image

    image_ratio = image.width / image.height
    image_area = image.width * image.height

    best_ratio = float("inf")
    scored_candidates = []
    for model_width, model_height in candidates:
        model_ratio = model_width / model_height
        model_area = model_width * model_height
        ratio_delta = abs(math.log(image_ratio) - math.log(model_ratio))
        area_delta = abs(math.log(image_area) - math.log(model_area))
        scored_candidates.append(((model_width, model_height), ratio_delta, area_delta))
        if ratio_delta < best_ratio:
            best_ratio = ratio_delta

    eps = 1e-12
    best_ratio_candidates = [c for c in scored_candidates if c[1] <= best_ratio + eps]
    best = min(best_ratio_candidates, key=lambda x: (x[2], x[0][0] * x[0][1]))
    best_w, best_h = best[0]

    if (best_w != image.width or best_h != image.height) and logger is not None:
        logger.warning(f"Scaling input image from {image.width}x{image.height} to {best_w}x{best_h}")

    return image.resize((best_w, best_h))


def build_vision_chat_messages(image: Image.Image, prompt: str) -> List[Dict]:
    """Build single-turn vision chat messages for OCR-style models."""
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]


def preprocess_vision_inputs(
    processor,
    messages: List[Dict],
    images: List[Image.Image],
    logger: Optional[logging.Logger] = None,
) -> Dict[str, torch.Tensor]:
    """Apply chat template and run processor to get model inputs."""
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if logger is not None:
        logger.debug(f"Processed text: {text}")
        logger.debug(f"image shape: {images[0].size}")
    return processor(text=text, images=images, return_tensors="pt")
