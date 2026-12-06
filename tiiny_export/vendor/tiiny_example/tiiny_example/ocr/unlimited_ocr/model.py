import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from tiiny_example.common import Sampler
from tiiny_example.common.logging import get_logger
from tiiny_example.common.onnx_session import create_optimized_session
from tiiny_example.common.session import (
    CraftSession,
    HmSession,
    install_weight_packages,
    load_session,
    load_tcim,
)
from tiiny_example.llm.special_tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.ocr.unlimited_ocr.image_processor import (
    fit_single_view,
    load_image,
    preprocess_image,
    select_crop_ratio,
)


logger = get_logger(__name__)


class OnnxGraph:
    """Adapter that gives a CPU ONNX graph the one-input ``forward`` shape the runtime uses.

    The exporter ships the SAM encoder and the CLIP projector as CPU ONNX
    graphs rather than HMMs, so they are executed with onnxruntime instead of
    the Tiiny runtime.  ``encode_image`` only ever feeds a single tensor and
    reads a single output, which keeps this wrapper small.
    """

    def __init__(self, session, input_name: str, output_name: str, input_shape=None):
        self.session = session
        self.input_name = input_name
        self.output_name = output_name
        self.input_shape = tuple(input_shape) if input_shape is not None else None

    def forward(self, inputs):
        array = inputs[0]
        if isinstance(array, torch.Tensor):
            array = array.detach().cpu().numpy()
        array = np.ascontiguousarray(array, dtype=np.float32)
        if self.input_shape is not None and len(self.input_shape) == array.ndim:
            mismatched = [
                (index, expected, actual)
                for index, (expected, actual) in enumerate(zip(self.input_shape, array.shape))
                if expected is not None and expected != actual
            ]
            if mismatched:
                raise ValueError(
                    f"{self.input_name} expects shape {self.input_shape}, got {tuple(array.shape)} "
                    f"(mismatched axes: {mismatched})"
                )
        outputs = self.session.run([self.output_name], {self.input_name: array})
        return [torch.from_numpy(outputs[0])]


@dataclass
class UnlimitedOCRPreparedInputs:
    input_ids: torch.Tensor
    images_seq_mask: torch.Tensor
    images_crop: torch.Tensor
    images_ori: torch.Tensor
    images_spatial_crop: torch.Tensor
    original_image: Optional[Image.Image] = None


def re_match(text):
    ref_pattern = r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)"
    matches = re.findall(ref_pattern, text, re.DOTALL)

    det_pattern = r"(<\|det\|>\s*([A-Za-z_][\w-]*)\s*(\[[^\]]+\])\s*<\|/det\|>)"
    for full_match, label, box in re.findall(det_pattern, text, re.DOTALL):
        matches.append((full_match, label, box))

    mathes_image = []
    mathes_other = []
    for a_match in matches:
        if a_match[1].strip() == "image" or "<|ref|>image<|/ref|>" in a_match[0]:
            mathes_image.append(a_match[0])
        else:
            mathes_other.append(a_match[0])
    return matches, mathes_image, mathes_other


def extract_coordinates_and_label(ref_text, image_width, image_height):

    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])
        if cor_list and isinstance(cor_list[0], (int, float)):
            cor_list = [cor_list]
    except Exception as e:
        logger.warning("Failed to parse reference coordinates: %s", e)
        return None

    return (label_type, cor_list)


def draw_bounding_boxes(image, refs, ouput_path, image_prefix=""):

    image_width, image_height = image.size

    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new("RGBA", img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    img_idx = 0

    for i, ref in enumerate(refs):
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result

                color = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))

                color_a = color + (20,)
                for points in points_list:
                    x1, y1, x2, y2 = points

                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)

                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    if label_type == "image":
                        try:
                            cropped = image.crop((x1, y1, x2, y2))
                            cropped.save(f"{ouput_path}/images/{image_prefix}{img_idx}.jpg")
                        except Exception as e:
                            logger.warning("Failed to crop image box: %s", e)
                        img_idx += 1

                    try:
                        if label_type == "title":
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        else:
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        text_x = x1
                        text_y = max(0, y1 - 15)

                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        draw.rectangle(
                            [text_x, text_y, text_x + text_width, text_y + text_height], fill=(255, 255, 255, 30)
                        )

                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except Exception:
                        pass
        except Exception:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image, ref_texts, output_path, image_prefix=""):

    result_image = draw_bounding_boxes(image, ref_texts, output_path, image_prefix=image_prefix)

    return result_image


def text_encode(tokenizer, text: str, bos: bool = True, eos: bool = False):
    t = tokenizer.encode(text, add_special_tokens=False)
    bos_id = 0
    eos_id = 1
    if bos:
        t = [bos_id] + t
    if eos:
        t = t + [eos_id]

    return t


def build_tokenizer(tokenizer_dir: str):
    """Load this checkpoint's tokenizer without the Llama wrapper.

    ``AutoTokenizer`` (see :func:`build_tokenizer_from_dir`) resolves this
    package to ``transformers.models.llama.tokenization_llama.LlamaTokenizer``
    even though ``tokenizer.json`` declares ``LlamaTokenizerFast``.  That class
    keeps the ByteLevel backend but layers a SentencePiece-style converter on
    top of it, which corrupts the tokenizer in both directions:

        encode("document parsing.") -> [34030, 1789, 33680, 16]   (wrong ids)
        decode([671, 6102, 294])     -> "Thecapitalof"            (no spaces)
        decode([121695, 19053])      -> "aside_textĠ["            (literal Ġ/Ċ)

    The wrong ids go straight into the text graph, so the prompt itself is
    malformed; the literal ``Ġ`` also leaks into the markings parsed by
    :func:`re_match`.  Building ``PreTrainedTokenizerFast`` from the packaged
    ``tokenizer.json`` keeps the backend untouched and fixes both.
    """
    tokenizer_file = os.path.join(str(tokenizer_dir), "tokenizer.json")
    if os.path.isfile(tokenizer_file):
        try:
            return PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir))
        except Exception as exc:
            logger.warning(f"PreTrainedTokenizerFast failed for {tokenizer_dir} ({exc}); falling back")
    return build_tokenizer_from_dir(tokenizer_dir)


class UnlimitedOCRModel:
    image_token = "<image>"
    image_token_id = 128815
    stop_str = "<｜end▁of▁sentence｜>"
    # Tile-count cap of the reference preprocessing.  Lowering it is the only
    # lever that actually frees context: the tile grid follows from the aspect
    # ratio, so uniformly downscaling the image does not change it.
    max_crop_tiles = 32
    patch_size = 16
    downsample_ratio = 4

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        tcim = load_tcim()
        self.model_dir = Path(model_dir).expanduser().resolve()
        config_path = self.model_dir / "config.json"
        with config_path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
            self.config = config
            self.num_layers = config["num_layers"]
            self.prefill_length = config["prefill_length"]
            self.context_length = config["context_length"]
            self.hidden_size = config["hidden_size"]
            self.sliding_window = config["sliding_window"]

        self.weight_manager = tcim.runtime.WeightManager(0) if weight_manager is None else weight_manager
        install_weight_packages(config, self.model_dir, self.weight_manager, tcim=tcim)

        prefill_path = self.model_dir / config["prefill_path"]
        decode_path = self.model_dir / config["decode_path"]
        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None

        logger.info("Load prefill model")
        self.prefill = load_session(prefill_path, self.weight_manager, ports_path=prefill_ports, tcim=tcim)
        self._is_craft = isinstance(self.prefill, CraftSession)

        logger.info("Load decode model")
        if self._is_craft:
            self.decode = load_session(
                decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_all_caches=True,
                tcim=tcim,
            )
            self.prefill.bind_shared_caches(self.decode)
        else:
            option2 = tcim.runtime.Option(self.weight_manager)
            dummy_tensor_names = [f"model_layers_{i}_self_attn_kcache_input" for i in range(self.num_layers)] + [
                f"model_layers_{i}_self_attn_vcache_input" for i in range(self.num_layers)
            ]
            option2.set_dummy_tensors(dummy_tensor_names)
            self.decode = HmSession(tcim.runtime.load(str(decode_path), option=option2))

            for tensor_name in dummy_tensor_names:
                prefill_cache = self.prefill.model.get_dev_input(tensor_name)
                self.decode.model.set_input(tensor_name, prefill_cache)

        rope_cfg = config.get("rope") if isinstance(config.get("rope"), dict) else None
        self._uses_runtime_rope = bool(
            rope_cfg
            and rope_cfg.get("policy") == "runtime_cos_sin"
            and (self.prefill.has_input(rope_cfg.get("cos_input", "rope_cos")))
        )
        self._rope_inv_freq = None
        self._rope_position_scale = 1.0
        self._rope_attention_scale = 1.0
        if self._uses_runtime_rope:
            rope_params = load_file(str(self.model_dir / rope_cfg["parameters_path"]))
            self._rope_inv_freq = rope_params["inv_freq"].float().contiguous()
            if "position_scale" in rope_params:
                self._rope_position_scale = float(rope_params["position_scale"].item())
            if "attention_scale" in rope_params:
                self._rope_attention_scale = float(rope_params["attention_scale"].item())

        logger.info("Attention mask shapes")
        self.prefill_attention_mask_shape = self._find_attention_mask_shape(self.prefill)
        self.decode_attention_mask_shape = self._find_attention_mask_shape(self.decode)

        logger.info("Load tokenizer")
        tokenizer_dir = str(self.model_dir / config["tokenizer_dir"])
        self.tokenizer = build_tokenizer(tokenizer_dir)

        logger.info("Load token embedding")
        token_embedding_path = str(self.model_dir / config["token_embedding_path"])
        token_embedding_weight = load_file(token_embedding_path)["weight"]
        self.token_embedding_weight = token_embedding_weight.to(torch.float16)

        self.vision_config = config.get("vision", {})
        self.vision_enabled = bool(self.vision_config.get("enabled", False))
        if self.vision_enabled:
            self._load_vision_artifacts(self.model_dir)

        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - t0)

    @staticmethod
    def _vision_asset(vision: dict, *keys: str, subkey: str = "1") -> str:
        """Resolve a vision asset that is either a plain path or a per-batch dict.

        Older packages spelled the local graphs as ``{"1": "....onnx"}``; the
        current exporter emits a single ``..._path`` string.  Accept both so one
        runtime covers either layout.
        """
        for key in keys:
            if key not in vision:
                continue
            value = vision[key]
            if isinstance(value, dict):
                if subkey not in value:
                    raise KeyError(f"vision[{key!r}] has no entry {subkey!r}: {sorted(value)}")
                return str(value[subkey])
            return str(value)
        raise KeyError(f"None of {keys!r} exists in the vision config: {sorted(vision)}")

    @staticmethod
    def _graph_shape(session, name: str):
        for value in session.get_inputs() + session.get_outputs():
            if value.name == name:
                return [dim if isinstance(dim, int) else None for dim in value.shape]
        raise KeyError(f"{name!r} is not an input or output of the ONNX graph")

    def _load_vision_artifacts(self, model_dir: str | Path):
        logger.info("Load vision models")
        model_dir = Path(model_dir)
        vision = self.vision_config

        sam_global_path = self._vision_asset(vision, "sam_global_path")
        projector_path = self._vision_asset(vision, "clip_projector_global_path", "clip_projector_path")
        sam_local_path = self._vision_asset(vision, "sam_local_path", "sam_local_paths")
        projector_local = self._vision_asset(
            vision, "clip_projector_local_path", "clip_projector_local_paths", "clip_projector_path"
        )

        self.sam_global = OnnxGraph(
            create_optimized_session(str(model_dir / sam_global_path)),
            "pixel_values",
            "sam_features",
            input_shape=[1, 3, None, None],
        )
        self.clip_projector_global = OnnxGraph(
            create_optimized_session(str(model_dir / projector_path)),
            "sam_features",
            "image_embeds",
        )
        self.sam_local = OnnxGraph(
            create_optimized_session(str(model_dir / sam_local_path)),
            "pixel_values",
            "sam_features",
            input_shape=[1, 3, None, None],
        )
        self.clip_projector_local = OnnxGraph(
            create_optimized_session(str(model_dir / projector_local)),
            "sam_features",
            "image_embeds",
        )

        # The image sizes and the merge grids both follow from the exported
        # graph shapes, so read them back instead of trusting the config to
        # repeat what the graph already fixes.
        global_input = [d for d in self._graph_shape(self.sam_global.session, "pixel_values") if d]
        local_input = [d for d in self._graph_shape(self.sam_local.session, "pixel_values") if d]
        global_output = self._graph_shape(self.sam_global.session, "sam_features")[2:]
        local_output = self._graph_shape(self.sam_local.session, "sam_features")[2:]

        self.global_image_size = int(vision.get("global_image_size", global_input[-1]))
        self.local_image_size = int(vision.get("local_image_size", local_input[-1]))
        self.global_grid = (
            tuple(int(v) for v in vision["global_grid"]) if "global_grid" in vision else tuple(global_output)
        )
        self.local_grid = tuple(int(v) for v in vision["local_grid"]) if "local_grid" in vision else tuple(local_output)
        self.global_tokens = int(vision.get("global_tokens", self.global_grid[0] * self.global_grid[1]))
        self.local_tokens_per_crop = int(vision.get("local_tokens_per_crop", self.local_grid[0] * self.local_grid[1]))
        self.local_batch_sizes = {int(size) for size in vision.get("local_batch_sizes", [1])}
        if 1 not in self.local_batch_sizes:
            raise ValueError("Only local batch size 1 is currently supported")

        vision_tokens = load_file(str(model_dir / vision["vision_asset_path"]))
        if "image_newline" not in vision_tokens or "view_seperator" not in vision_tokens:
            raise KeyError(f"Unexpected vision token keys: {sorted(vision_tokens)}")
        self.image_newline = vision_tokens["image_newline"].to(self.token_embedding_weight.dtype)
        self.view_seperator = vision_tokens["view_seperator"].to(self.token_embedding_weight.dtype)
        if self.image_newline.shape != (self.hidden_size,):
            raise ValueError(f"Invalid image_newline shape: {tuple(self.image_newline.shape)}")
        if self.view_seperator.shape != (self.hidden_size,):
            raise ValueError(f"Invalid view_seperator shape: {tuple(self.view_seperator.shape)}")

        logger.info(
            f"Vision: global {self.global_image_size}px grid {self.global_grid} "
            f"({self.global_tokens} tokens), local {self.local_image_size}px grid "
            f"{self.local_grid} ({self.local_tokens_per_crop} tokens per crop)"
        )

    def get_prefill_length(self) -> int:
        return self.prefill_length

    def get_embedding_length(self) -> int:
        return self.token_embedding_weight.shape[-1]

    def dump_input_infos(self, session: HmSession, name: str):
        for input_id in range(session.get_num_inputs()):
            logger.info(
                f"{name} input {input_id}: {session.get_input_name(input_id)} {session.get_input_shape(input_id)}"
            )

    def _find_attention_mask_shape(self, session: HmSession) -> Optional[tuple[int, ...]]:
        if session.has_input("attention_mask"):
            shape = tuple(session.input_shape("attention_mask"))
            if len(shape) in (2, 4):
                return shape

        if session.get_num_inputs() > 3:
            shape = tuple(session.get_input_shape(3))
            if len(shape) in (2, 4):
                return shape

        for input_id in range(session.get_num_inputs()):
            shape = tuple(session.get_input_shape(input_id))
            if len(shape) == 4 and shape[0] == 1 and shape[1] == 1:
                return shape
        return None

    def _build_rope_cos_sin(self, start_pos: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = (torch.arange(seq_len, dtype=torch.float32) + float(start_pos)) * self._rope_position_scale
        freqs = torch.outer(positions, self._rope_inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self._rope_attention_scale).unsqueeze(0).unsqueeze(0).contiguous().to(torch.float16)
        sin = (emb.sin() * self._rope_attention_scale).unsqueeze(0).unsqueeze(0).contiguous().to(torch.float16)
        return cos, sin

    def create_sliding_attention_mask(
        self,
        seq_len: int,
        valid_length: int,
        key_length: int,
        prefix_length: Optional[int] = None,
    ) -> torch.Tensor:
        query_positions = valid_length + torch.arange(seq_len).view(seq_len, 1)
        key_positions = torch.arange(key_length).view(1, key_length)
        causal_mask = key_positions <= query_positions

        if prefix_length is None:
            visible_mask = causal_mask
        else:
            decode_seen = query_positions - prefix_length + 1
            decode_start = prefix_length + torch.clamp(decode_seen - self.sliding_window, min=0)
            prefix_mask = key_positions < prefix_length
            decode_mask = (key_positions >= decode_start) & causal_mask
            visible_mask = torch.where(query_positions < prefix_length, causal_mask, prefix_mask | decode_mask)

        masked_value = torch.finfo(torch.float16).min
        mask = torch.masked_fill(
            torch.zeros_like(visible_mask, dtype=torch.float16),
            ~visible_mask,
            masked_value,
        )
        return mask.unsqueeze(0).unsqueeze(0)

    def _build_attention_mask(
        self,
        shape: Optional[tuple[int, ...]],
        seq_len: int,
        valid_length: int,
        prefix_length: Optional[int] = None,
    ):
        if shape is None:
            return np.ones((1, seq_len), dtype=np.float16)

        if len(shape) == 4:
            mask_seq_len = shape[-2]
            key_length = shape[-1]
            return self.create_sliding_attention_mask(mask_seq_len, valid_length, key_length, prefix_length)

        if len(shape) == 2:
            return np.ones(shape, dtype=np.float16)

        raise ValueError(f"Unsupported attention mask shape: {shape}")

    def preprocess_prompt(self, prompt: str) -> torch.Tensor:
        tokenized = [0] + text_encode(self.tokenizer, prompt.strip(), bos=False, eos=False)
        return torch.tensor(tokenized, dtype=torch.long).unsqueeze(0)

    def _prompt_text_length(self, prompt: str) -> int:
        """Tokens ``prompt`` spends besides its image placeholders, BOS included."""
        return 1 + sum(
            len(text_encode(self.tokenizer, split, bos=False, eos=False)) for split in prompt.split(self.image_token)
        )

    def _image_token_count(self, crop_ratio) -> int:
        """Tokens one image occupies when laid out on ``crop_ratio``.

        One placeholder per patch of each view, plus the separator that closes
        every tile row -- the grid :meth:`prepare_inputs` builds.
        """
        width_crop_num, height_crop_num = crop_ratio
        grid_h, grid_w = self.local_grid
        base_h, base_w = self.global_grid
        tokens = (base_w + 1) * base_h + 1
        if width_crop_num > 1 or height_crop_num > 1:
            tokens += (grid_w * width_crop_num + 1) * grid_h * height_crop_num
        return tokens

    def _fit_crop_ratio(self, width: int, height: int, image_size: int, budget: int):
        """Largest tile grid for an image that stays inside ``budget`` image tokens.

        Returns ``(max_num, crop_ratio)``, or ``None`` when even the smallest
        grid overflows.  The search runs over the tile-count cap rather than
        over a scale factor because the grid follows from the aspect ratio
        alone -- see :func:`select_crop_ratio` -- so shrinking the grid is what
        actually frees tokens, at the cost of each tile covering more image.
        """
        for max_num in range(self.max_crop_tiles, 1, -1):
            crop_ratio = select_crop_ratio(width, height, image_size=image_size, max_num=max_num)
            if self._image_token_count(crop_ratio) <= budget:
                return max_num, crop_ratio
        return None

    def _resolve_image_budget(self, prompt: str, max_image_tokens: Optional[int]) -> int:
        """Image tokens the prompt may spend and still leave room to decode one.

        The text graph is compiled for a fixed context, so this is a hard cap:
        exceeding it means the prefill no longer fits the KV cache.
        """
        budget = self.context_length - self._prompt_text_length(prompt) - 1
        if max_image_tokens is not None:
            budget = min(budget, int(max_image_tokens))
        return budget

    def _fit_image(self, image: Image.Image, image_size: int, budget: int, shrink_to_fit: bool):
        """Choose a tile layout for ``image`` that fits ``budget`` image tokens.

        Returns ``(image, crop_ratio, crop_max_num)``.  An image that already
        fits under the reference cap is returned untouched, so behaviour only
        changes for inputs that would otherwise have been rejected outright.
        """
        crop_ratio = select_crop_ratio(image.size[0], image.size[1], image_size=image_size)
        natural_tokens = self._image_token_count(crop_ratio)
        if natural_tokens <= budget:
            return image, crop_ratio, self.max_crop_tiles

        if not shrink_to_fit:
            raise ValueError(
                f"Image needs {natural_tokens} tokens at crop {crop_ratio} but only {budget} are "
                f"available in context {self.context_length}; pass shrink_to_fit=True to fit it "
                f"automatically, or compare against a graph exported with a larger context_length"
            )

        fitted = self._fit_crop_ratio(image.size[0], image.size[1], image_size, budget)
        if fitted is not None:
            max_num, crop_ratio = fitted
            logger.warning(
                f"Image needs {natural_tokens} tokens but only {budget} fit in context "
                f"{self.context_length}; lowering the crop tile cap to max_num={max_num} "
                f"gives crop {crop_ratio} ({self._image_token_count(crop_ratio)} tokens). "
                f"Each tile now covers more of the source, so small text will lose detail."
            )
            return image, crop_ratio, max_num

        resized = fit_single_view(image, image_size)
        single_view_tokens = self._image_token_count((1, 1))
        if single_view_tokens > budget:
            raise ValueError(
                f"Only {budget} tokens are available for the image in context "
                f"{self.context_length}, but even a single global view costs {single_view_tokens}. "
                f"Shorten the prompt or use a graph exported with a larger context_length"
            )
        logger.warning(
            f"Image needs {natural_tokens} tokens and no tile layout fits the {budget} available; "
            f"downscaling {image.size} to {resized.size} for a single global view "
            f"({single_view_tokens} tokens). Local crops are dropped, so expect coarser output."
        )
        return resized, (1, 1), 1

    def prepare_inputs(
        self,
        prompt: str,
        image_file: Optional[str] = None,
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True,
        max_image_tokens: Optional[int] = None,
        shrink_to_fit: bool = True,
    ) -> UnlimitedOCRPreparedInputs:
        prompt = prompt.strip()
        if image_file is None:
            input_ids = self.preprocess_prompt(prompt)
            images_seq_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            return UnlimitedOCRPreparedInputs(
                input_ids=input_ids,
                images_seq_mask=images_seq_mask,
                images_crop=torch.zeros((1, 3, image_size, image_size), dtype=torch.float32),
                images_ori=torch.zeros((1, 3, base_size, base_size), dtype=torch.float32),
                images_spatial_crop=torch.zeros((1, 2), dtype=torch.long),
            )

        if not self.vision_enabled:
            raise ValueError("This export config does not enable vision")
        if not crop_mode:
            raise ValueError("Only crop_mode=True is currently supported for this export")
        if base_size != self.global_image_size or image_size != self.local_image_size:
            raise ValueError(
                f"Unsupported image sizes: base_size={base_size}, image_size={image_size}; "
                f"expected {self.global_image_size}/{self.local_image_size}"
            )
        if self.image_token not in prompt:
            raise ValueError(f"Prompt must contain {self.image_token!r} when image_file is provided")

        text_splits = prompt.split(self.image_token)
        if len(text_splits) != 2:
            raise ValueError("Only one image token is currently supported")

        # Everything above is bookkeeping; everything below can cost minutes of
        # SAM/CLIP time.  Settle the layout while the image is still just a file
        # header so an oversized page fails before paying for preprocessing.
        image = load_image(image_file)
        if image is None:
            raise ValueError(f"Failed to load image: {image_file}")
        image = image.convert("RGB")

        budget = self._resolve_image_budget(prompt, max_image_tokens)
        image, crop_ratio, crop_max_num = self._fit_image(image, image_size, budget, shrink_to_fit)
        width_crop_num, height_crop_num = crop_ratio

        image_inputs = preprocess_image(
            image,
            base_size=base_size,
            image_size=image_size,
            max_num=max(crop_max_num, 2),
        )
        if tuple(image_inputs.crop_ratio) != tuple(crop_ratio):
            raise RuntimeError(
                f"crop layout drifted: predicted {crop_ratio} but preprocessing produced "
                f"{tuple(image_inputs.crop_ratio)}; the token budget was computed for the wrong grid"
            )

        tokenized_str = []
        images_seq_mask = []

        tokenized_sep = text_encode(self.tokenizer, text_splits[0], bos=False, eos=False)
        tokenized_str += tokenized_sep
        images_seq_mask += [False] * len(tokenized_sep)

        base_h, base_w = self.global_grid
        grid_h, grid_w = self.local_grid

        tokenized_image = ([self.image_token_id] * base_w + [self.image_token_id]) * base_h
        tokenized_image += [self.image_token_id]
        if width_crop_num > 1 or height_crop_num > 1:
            tokenized_image += ([self.image_token_id] * (grid_w * width_crop_num) + [self.image_token_id]) * (
                grid_h * height_crop_num
            )
        logger.info(f"Tokenized image: {len(tokenized_image)}")
        tokenized_str += tokenized_image
        images_seq_mask += [True] * len(tokenized_image)

        tokenized_sep = text_encode(self.tokenizer, text_splits[-1], bos=False, eos=False)
        tokenized_str += tokenized_sep
        images_seq_mask += [False] * len(tokenized_sep)

        tokenized_str = [0] + tokenized_str
        images_seq_mask = [False] + images_seq_mask

        return UnlimitedOCRPreparedInputs(
            input_ids=torch.tensor(tokenized_str, dtype=torch.long).unsqueeze(0),
            images_seq_mask=torch.tensor(images_seq_mask, dtype=torch.bool).unsqueeze(0),
            images_crop=image_inputs.images_crop,
            images_ori=image_inputs.images_ori,
            images_spatial_crop=image_inputs.images_spatial_crop,
            original_image=image_inputs.image,
        )

    def _normalize_projector_output(
        self,
        features: torch.Tensor,
        expected_batch: int,
        expected_tokens: int,
        name: str,
    ) -> torch.Tensor:
        features = torch.as_tensor(features)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        elif features.dim() == 4:
            if features.shape[-1] == self.hidden_size:
                features = features.reshape(features.shape[0], -1, self.hidden_size)
            elif features.shape[1] == self.hidden_size:
                features = features.permute(0, 2, 3, 1).reshape(features.shape[0], -1, self.hidden_size)
            else:
                raise ValueError(f"Unsupported {name} feature shape: {tuple(features.shape)}")
        if features.dim() != 3:
            raise ValueError(f"Unsupported {name} feature rank: {tuple(features.shape)}")
        if features.shape[0] != expected_batch:
            raise ValueError(f"{name} batch mismatch: got {features.shape[0]}, expected {expected_batch}")
        if features.shape[1] != expected_tokens:
            raise ValueError(f"{name} token mismatch: got {features.shape[1]}, expected {expected_tokens}")
        if features.shape[2] != self.hidden_size:
            raise ValueError(f"{name} hidden mismatch: got {features.shape[2]}, expected {self.hidden_size}")
        return features.to(self.token_embedding_weight.dtype)

    def encode_image(self, prepared: UnlimitedOCRPreparedInputs) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not hasattr(self, "_profile_timings"):
            self._profile_timings = {"sam": 0.0, "clip": 0.0, "text": 0.0}

        start_time = time.time()
        global_sam_features = self.sam_global.forward([prepared.images_ori.to(torch.float32)])[0]
        self._profile_timings["sam"] += time.time() - start_time

        start_time = time.time()
        global_features = self.clip_projector_global.forward([global_sam_features])[0]
        self._profile_timings["clip"] += time.time() - start_time
        global_features = self._normalize_projector_output(
            global_features,
            expected_batch=1,
            expected_tokens=self.global_tokens,
            name="global",
        )[0]

        width_crop_num, height_crop_num = prepared.images_spatial_crop[0].tolist()
        if width_crop_num <= 1 and height_crop_num <= 1:
            return global_features, None

        local_features = []
        expected_tokens = self.local_tokens_per_crop
        expected_crops = width_crop_num * height_crop_num
        if prepared.images_crop.shape[0] != expected_crops:
            raise ValueError(
                f"Local crop count mismatch: got {prepared.images_crop.shape[0]}, expected {expected_crops}"
            )
        for crop in prepared.images_crop:
            crop_batch = crop.unsqueeze(0).to(torch.float32)
            start_time = time.time()
            local_sam_features = self.sam_local.forward([crop_batch])[0]
            self._profile_timings["sam"] += time.time() - start_time

            start_time = time.time()
            local_projected = self.clip_projector_local.forward([local_sam_features])[0]
            self._profile_timings["clip"] += time.time() - start_time
            local_projected = self._normalize_projector_output(
                local_projected,
                expected_batch=1,
                expected_tokens=expected_tokens,
                name="local",
            )[0]
            local_features.append(local_projected)
        return global_features, torch.stack(local_features, dim=0)

    def _append_row_newline(self, features: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        features = features.view(rows, cols, self.hidden_size)
        newline = self.image_newline.view(1, 1, self.hidden_size).expand(rows, 1, self.hidden_size)
        return torch.cat([features, newline], dim=1).reshape(-1, self.hidden_size)

    def pack_image_embeddings(
        self,
        global_features: torch.Tensor,
        local_features: Optional[torch.Tensor],
        images_spatial_crop: torch.Tensor,
    ) -> torch.Tensor:
        global_h, global_w = self.global_grid
        global_packed = self._append_row_newline(global_features, global_h, global_w)
        view_separator = self.view_seperator.view(1, self.hidden_size)

        if local_features is None:
            return torch.cat([global_packed, view_separator], dim=0)

        width_crop_num, height_crop_num = images_spatial_crop[0].tolist()
        local_h, local_w = self.local_grid
        local_features = local_features.view(
            height_crop_num,
            width_crop_num,
            local_h,
            local_w,
            self.hidden_size,
        )
        local_features = local_features.permute(0, 2, 1, 3, 4).reshape(
            height_crop_num * local_h,
            width_crop_num * local_w,
            self.hidden_size,
        )
        newline = self.image_newline.view(1, 1, self.hidden_size).expand(height_crop_num * local_h, 1, self.hidden_size)
        local_packed = torch.cat([local_features, newline], dim=1).reshape(-1, self.hidden_size)
        return torch.cat([local_packed, global_packed, view_separator], dim=0)

    def prepare_inputs_embeds(self, prepared: UnlimitedOCRPreparedInputs) -> torch.Tensor:
        inputs_embeds = F.embedding(prepared.input_ids, self.token_embedding_weight)
        if prepared.images_seq_mask.any():
            global_features, local_features = self.encode_image(prepared)
            image_embeddings = self.pack_image_embeddings(
                global_features, local_features, prepared.images_spatial_crop
            ).to(inputs_embeds.dtype)
            image_token_count = int(prepared.images_seq_mask.sum().item())
            if image_token_count != image_embeddings.shape[0]:
                raise ValueError(
                    f"Image embedding/token mismatch: mask has {image_token_count}, "
                    f"packed embeddings have {image_embeddings.shape[0]}"
                )
            inputs_embeds[0].masked_scatter_(prepared.images_seq_mask[0].unsqueeze(-1), image_embeddings)
        return inputs_embeds

    def llm_prefill(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        input_length: Optional[int] = None,
        base_valid_length: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            inputs_embeds = F.embedding(input_ids, self.token_embedding_weight)
        elif input_ids is not None:
            raise ValueError("Pass either input_ids or inputs_embeds, not both")

        if inputs_embeds.dim() != 3 or inputs_embeds.shape[0] != 1:
            raise ValueError(f"Expected inputs_embeds shape [1, seq, hidden], got {tuple(inputs_embeds.shape)}")
        if inputs_embeds.shape[-1] != self.hidden_size:
            raise ValueError(f"Hidden size mismatch: got {inputs_embeds.shape[-1]}, expected {self.hidden_size}")

        input_length = inputs_embeds.shape[1] if input_length is None else input_length
        inputs_embeds = inputs_embeds[:, :input_length].to(torch.float16)
        logits = None

        for valid_length_val in tqdm(range(0, input_length, self.prefill_length)):
            current_length_val = min(input_length - valid_length_val, self.prefill_length)
            prefill_input_embeds = inputs_embeds[:, valid_length_val : valid_length_val + current_length_val]

            if current_length_val < self.prefill_length:
                padding_length = self.prefill_length - current_length_val
                prefill_input_embeds = F.pad(prefill_input_embeds, (0, 0, 0, padding_length), mode="constant", value=0)

            valid_pos = valid_length_val + base_valid_length
            attention_mask = self._build_attention_mask(
                self.prefill_attention_mask_shape,
                self.prefill_length,
                valid_pos,
            )
            forward_inputs = [
                prefill_input_embeds,
                np.array([valid_pos], dtype=np.int32),
                np.array([current_length_val], dtype=np.int32),
                attention_mask,
            ]
            if self._uses_runtime_rope:
                rope_cos, rope_sin = self._build_rope_cos_sin(valid_pos, self.prefill_length)
                forward_inputs.extend([rope_cos, rope_sin])
            logits = self.prefill.forward(forward_inputs)[0]

        if logits is None:
            raise ValueError("inputs_embeds must contain at least one token")
        return logits

    def llm_decode(self, token_id: int, current_length: int, prefix_length: int) -> torch.Tensor:
        decode_input_ids = torch.tensor([[token_id]], dtype=torch.long)
        decode_input_embeds = F.embedding(decode_input_ids, self.token_embedding_weight).reshape(1, 1, -1)
        attention_mask = self._build_attention_mask(self.decode_attention_mask_shape, 1, current_length, prefix_length)

        forward_inputs = [
            decode_input_embeds,
            np.array([current_length], dtype=np.int32),
            np.array([1], dtype=np.int32),
            attention_mask,
        ]
        if self._uses_runtime_rope:
            rope_cos, rope_sin = self._build_rope_cos_sin(current_length, 1)
            forward_inputs.extend([rope_cos, rope_sin])
        return self.decode.forward(forward_inputs)[0]

    def _sample_token(self, logits: torch.Tensor, sampler: Optional[Callable], input_ids: torch.Tensor) -> int:
        if sampler is None:
            return int(logits.reshape(-1, logits.shape[-1])[-1].argmax().item())
        token_id = sampler(logits.reshape(-1, logits.shape[-1])[-1], input_ids)
        return int(token_id.item() if hasattr(token_id, "item") else token_id)

    def _eos_token_ids(self) -> set[int]:
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is None and hasattr(self.tokenizer, "tokenizer"):
            eos_token_id = getattr(self.tokenizer.tokenizer, "eos_token_id", None)
        if eos_token_id is None:
            return set()
        if isinstance(eos_token_id, (list, tuple, set)):
            return {int(token_id) for token_id in eos_token_id}
        return {int(eos_token_id)}

    def _decode_tokens(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        if hasattr(self.tokenizer, "decode"):
            try:
                return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
            except TypeError:
                return self.tokenizer.decode(token_ids)
        if hasattr(self.tokenizer, "tokenizer") and hasattr(self.tokenizer.tokenizer, "decode"):
            return self.tokenizer.tokenizer.decode(token_ids)
        raise AttributeError("Tokenizer does not provide decode()")

    @torch.inference_mode()
    def generate_from_prepared(
        self,
        prepared: UnlimitedOCRPreparedInputs,
        max_out_len: int = -1,
        sampler: Optional[Sampler] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        start_time = time.perf_counter()
        self._profile_timings = {"sam": 0.0, "clip": 0.0, "text": 0.0}
        if sampler is not None and hasattr(sampler, "reset"):
            sampler.reset()

        prompt_len = prepared.input_ids.numel()
        if prompt_len >= self.context_length:
            raise ValueError(f"Input length {prompt_len} exceeds context length {self.context_length}")
        available_tail_len = self.context_length - prompt_len - 1
        if available_tail_len <= 0:
            raise ValueError(
                f"Input length {prompt_len} leaves no room for sliding-window decode in context {self.context_length}"
            )
        refresh_tail_len = min(self.sliding_window, available_tail_len)
        if max_out_len == -1:
            max_out_len = self.context_length - prompt_len

        if self._is_craft:
            self.prefill.reset_caches()
        prompt_inputs_embeds = self.prepare_inputs_embeds(prepared)
        prefill_start = time.perf_counter()
        logits = self.llm_prefill(inputs_embeds=prompt_inputs_embeds)
        prefill_seconds = time.perf_counter() - prefill_start
        context_ids = prepared.input_ids.reshape(1, -1)
        active_length = prompt_len
        token_id = self._sample_token(logits, sampler, context_ids)
        eos_token_ids = self._eos_token_ids()
        generated_ids: list[int] = []
        emitted_text = ""
        refresh_count = 0

        def refresh_context_from_tail() -> torch.Tensor:
            nonlocal active_length, refresh_count

            tail_ids = generated_ids[-refresh_tail_len:]
            tail_tensor = torch.tensor([tail_ids], dtype=torch.long)
            tail_embeds = F.embedding(tail_tensor, self.token_embedding_weight)
            refresh_embeds = torch.cat([prompt_inputs_embeds, tail_embeds], dim=1)
            active_length = refresh_embeds.shape[1]
            refresh_count += 1
            logger.info(
                "Sliding-window refresh %d: tail=%d, active_length=%d", refresh_count, len(tail_ids), active_length
            )
            return self.llm_prefill(inputs_embeds=refresh_embeds)

        decode_start = time.perf_counter()
        decode_steps = 0
        for _ in range(max_out_len):
            if token_id in eos_token_ids:
                break

            generated_ids.append(token_id)
            text = self._decode_tokens(generated_ids)
            if stream_callback is not None and text != emitted_text:
                stream_callback(text[len(emitted_text) :])
                emitted_text = text

            current_context = torch.cat([context_ids, torch.tensor([generated_ids], dtype=torch.long)], dim=-1)
            if active_length >= self.context_length:
                logits = refresh_context_from_tail()
            else:
                logits = self.llm_decode(token_id, active_length, prompt_len)
                active_length += 1
                decode_steps += 1
            token_id = self._sample_token(logits, sampler, current_context)
        decode_seconds = time.perf_counter() - decode_start if decode_steps else 0.0

        output = self._decode_tokens(generated_ids) if generated_ids else ""
        if output.endswith(self.stop_str):
            output = output[: -len(self.stop_str)]
        output = output.strip()
        total_seconds = time.perf_counter() - start_time
        self._profile_timings["text"] = prefill_seconds + decode_seconds
        self.last_stats = {
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated_ids),
            "sam_seconds": self._profile_timings["sam"],
            "clip_seconds": self._profile_timings["clip"],
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": prompt_len / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": decode_steps / decode_seconds if decode_seconds > 0 else 0.0,
            "total_seconds": total_seconds,
        }
        logger.info(
            "SAM time: %.2fs, CLIP time: %.2fs, prefill: %.2fs (%.2f tok/s), decode: %.2fs (%.2f tok/s)",
            self._profile_timings["sam"],
            self._profile_timings["clip"],
            prefill_seconds,
            self.last_stats["prefill_tps"],
            decode_seconds,
            self.last_stats["decode_tps"],
        )
        logger.info("Sliding-window refreshes: %d", refresh_count)
        logger.info("Generated %d tokens in %.2fs", len(generated_ids), total_seconds)
        return output

    def _save_results(self, output: str, prepared: UnlimitedOCRPreparedInputs, output_path: str) -> None:
        if not output_path:
            raise ValueError("output_path must be provided when save_results=True")

        os.makedirs(output_path, exist_ok=True)
        os.makedirs(os.path.join(output_path, "images"), exist_ok=True)

        markdown_output = output
        if prepared.original_image is not None:
            matches_ref, matches_images, matches_other = re_match(output)
            result_image = process_image_with_refs(prepared.original_image, matches_ref, output_path)

            for idx, a_match_image in enumerate(matches_images):
                markdown_output = markdown_output.replace(a_match_image, f"![](images/{idx}.jpg)\n")
            for a_match_other in matches_other:
                markdown_output = markdown_output.replace(a_match_other, "")

            result_image.save(os.path.join(output_path, "result_with_boxes.jpg"))

        markdown_output = (
            markdown_output.replace("\\coloneqq", ":=")
            .replace("\\eqqcolon", "=:")
            .replace("<｜/constrain｜>", "")
            .replace("<｜constrain｜>", "")
        )
        with open(os.path.join(output_path, "result.md"), "w", encoding="utf-8") as afile:
            afile.write(markdown_output)

    @torch.inference_mode()
    def infer(
        self,
        prompt: str = "<image>document parsing.",
        image_file: Optional[str] = None,
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True,
        max_length: int = 32768,
        max_out_len: int = -1,
        sampler: Optional[Sampler] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        output_path: str = "",
        save_results: bool = True,
        max_image_tokens: Optional[int] = None,
        shrink_to_fit: bool = True,
    ) -> str:
        prepared = self.prepare_inputs(
            prompt=prompt,
            image_file=image_file,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            max_image_tokens=max_image_tokens,
            shrink_to_fit=shrink_to_fit,
        )
        if max_out_len == -1:
            max_out_len = max_length - prepared.input_ids.numel()
        output = self.generate_from_prepared(
            prepared,
            max_out_len=max_out_len,
            sampler=sampler,
            stream_callback=stream_callback,
        )
        if save_results:
            self._save_results(output, prepared, output_path)
        return output

    @torch.inference_mode()
    def chat(
        self,
        prompt: str,
        max_out_len: int = -1,
        sampler: Optional[Sampler] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        prepared = self.prepare_inputs(prompt=prompt)
        return self.generate_from_prepared(
            prepared, max_out_len=max_out_len, sampler=sampler, stream_callback=stream_callback
        )
