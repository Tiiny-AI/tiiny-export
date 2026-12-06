from abc import ABC
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

from tiiny_example.common.logging import get_logger


logger = get_logger(__name__)


@dataclass
class SingleImagePreprocessOutput:
    image: Image.Image
    images_crop: torch.Tensor
    images_ori: torch.Tensor
    images_spatial_crop: torch.Tensor
    crop_ratio: Tuple[int, int]


def load_image(image_path):
    try:
        image = Image.open(image_path)
        return ImageOps.exif_transpose(image)
    except Exception as e:
        logger.warning("Failed to apply EXIF transpose for %s: %s", image_path, e)
        try:
            return Image.open(image_path)
        except Exception:
            return None


def fit_single_view(image: Image.Image, image_size: int = 640) -> Image.Image:
    """Downscale ``image`` until it fits one tile, the last resort for oversized pages.

    Collapsing to a single view throws away the local crops entirely, so this
    costs far more detail than lowering the tile cap.  It is only reached when
    even the smallest multi-tile grid overflows the context.
    """
    width, height = image.size
    scale = min(1.0, image_size / max(width, height))
    if scale >= 1.0:
        return image
    return image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def candidate_crop_ratios(min_num: int = 2, max_num: int = 32):
    """Every ``(width_crop, height_crop)`` tile grid holding ``min_num..max_num`` tiles."""
    ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    return sorted(ratios, key=lambda x: x[0] * x[1])


def select_crop_ratio(width: int, height: int, image_size: int = 640, min_num: int = 2, max_num: int = 32):
    """Pick the tile grid for an image without resizing or cropping a single pixel.

    Mirrors :func:`preprocess_single_image`, including its escape hatch for
    images that already fit in one tile, so a caller can price an image before
    paying for its preprocessing.

    Worth knowing: the grid follows from the aspect ratio alone, so uniformly
    downscaling an image leaves :func:`find_closest_aspect_ratio`'s answer
    unchanged and buys no tokens.  ``max_num`` is the knob that trades detail
    for a smaller grid.
    """
    if width <= image_size and height <= image_size:
        return (1, 1)
    return tuple(
        find_closest_aspect_ratio(width / height, candidate_crop_ratios(min_num, max_num), width, height, image_size)
    )


def dynamic_preprocess(image, min_num=2, max_num=32, image_size=640, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, candidate_crop_ratios(min_num, max_num), orig_width, orig_height, image_size
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images, target_aspect_ratio


def normalize_transform(mean, std):
    def normalize(tensor: torch.Tensor) -> torch.Tensor:
        current_mean = [0.0] * len(std) if mean is None else mean
        current_std = [1.0] * len(current_mean) if std is None else std
        mean_tensor = torch.tensor(current_mean, dtype=tensor.dtype).view(-1, 1, 1)
        std_tensor = torch.tensor(current_std, dtype=tensor.dtype).view(-1, 1, 1)
        return (tensor - mean_tensor) / std_tensor

    if mean is None and std is None:
        return None
    return normalize


class BaseTransform(ABC):
    def set_rng(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        pass

    @property
    def default_shape(self):
        raise NotImplementedError


class BasicImageTransform(BaseTransform):
    def __init__(
        self,
        mean: Optional[Tuple[float, float, float]] = (0.5, 0.5, 0.5),
        std: Optional[Tuple[float, float, float]] = (0.5, 0.5, 0.5),
        normalize: bool = True,
    ):
        self.mean = mean
        self.std = std
        self.normalize = normalize_transform(mean, std) if normalize else None

    def __call__(self, x):
        array = np.asarray(x, dtype=np.float32) / 255.0
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        if array.shape[-1] == 4:
            array = array[..., :3]
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        if self.normalize is not None:
            tensor = self.normalize(tensor)
        return tensor


def image_transform(image: Image.Image) -> torch.Tensor:
    return BasicImageTransform()(image)


def load_pil_images(conversations: List[Dict[str, str]]) -> List[Image.Image]:
    pil_images = []
    for message in conversations:
        if "images" not in message:
            continue
        for image_path in message["images"]:
            pil_img = load_image(image_path)
            pil_img = pil_img.convert("RGB")
            pil_images.append(pil_img)
    return pil_images


def preprocess_single_image(
    image_file: str, base_size: int = 1024, image_size: int = 640, min_num: int = 2, max_num: int = 32
) -> SingleImagePreprocessOutput:
    image = load_image(image_file)
    if image is None:
        raise ValueError(f"Failed to load image: {image_file}")
    return preprocess_image(image, base_size=base_size, image_size=image_size, min_num=min_num, max_num=max_num)


def preprocess_image(
    image: Image.Image, base_size: int = 1024, image_size: int = 640, min_num: int = 2, max_num: int = 32
) -> SingleImagePreprocessOutput:
    image = image.convert("RGB")

    if image.size[0] <= image_size and image.size[1] <= image_size:
        crop_ratio = (1, 1)
        images_crop_raw = []
    else:
        images_crop_raw, crop_ratio = dynamic_preprocess(image, min_num=min_num, max_num=max_num, image_size=image_size)
        crop_ratio = tuple(crop_ratio)

    global_view = ImageOps.pad(image, (base_size, base_size), color=(127, 127, 127))
    images_ori = image_transform(global_view).to(torch.float32).unsqueeze(0)

    width_crop_num, height_crop_num = crop_ratio
    images_crop_list = []
    if width_crop_num > 1 or height_crop_num > 1:
        for crop in images_crop_raw:
            images_crop_list.append(image_transform(crop).to(torch.float32))

    if images_crop_list:
        images_crop = torch.stack(images_crop_list, dim=0)
    else:
        images_crop = torch.zeros((1, 3, base_size, base_size), dtype=torch.float32)

    return SingleImagePreprocessOutput(
        image=image,
        images_crop=images_crop,
        images_ori=images_ori,
        images_spatial_crop=torch.tensor([[width_crop_num, height_crop_num]], dtype=torch.long),
        crop_ratio=(width_crop_num, height_crop_num),
    )
