from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from tiiny_example.common import HmSession
from tiiny_example.common.logging import get_logger
from tiiny_example.common.session import install_weight_packages, load_session, load_tcim
from tiiny_example.ocr.pp_ocrv6.processor import (
    PPOCRv6CTCDecoder,
    PPOCRv6RuntimePreprocessor,
)


logger = get_logger(__name__)


@dataclass(frozen=True)
class PPOCRv6RecCredit:
    image_width: int = 0
    image_height: int = 0


class PPOCRv6RecModel:
    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        config_path = self.model_dir / "config.json"
        with config_path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.model_name = config["model_name"]
        self.image_height = int(config["image_height"])
        self.batch_size = int(config.get("batch_size", 1))
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        self.input_name = config["input_name"]
        self.output_name = config["output_name"]
        self.width_buckets = sorted(int(width) for width in config["width_buckets"])

        hf_model_path = self.model_dir / config["hf_model_path"]
        preprocessor_config_path = hf_model_path / "preprocessor_config.json"
        with preprocessor_config_path.open("r", encoding="utf-8") as preprocessor_file:
            preprocessor_config = json.load(preprocessor_file)

        self.max_image_width = int(preprocessor_config.get("max_image_width", self.width_buckets[-1]))
        self.decoder = PPOCRv6CTCDecoder(character_list=preprocessor_config["character_list"])
        self.preprocessor = PPOCRv6RuntimePreprocessor(
            image_height=self.image_height,
            width_buckets=self.width_buckets,
        )

        tcim = load_tcim()
        self.weight_manager = tcim.runtime.WeightManager(0) if weight_manager is None else weight_manager
        install_weight_packages(config, self.model_dir, self.weight_manager, tcim=tcim)
        self.rec_dict: Dict[PPOCRv6RecCredit, HmSession] = {}
        for model_info in config["models"]:
            image_width = int(model_info["image_width"])
            image_height = int(model_info["image_height"])
            credit = PPOCRv6RecCredit(image_width=image_width, image_height=image_height)
            hmm_rec_path = self.model_dir / model_info["hmm_rec_path"]
            ports_path = self.model_dir / model_info["rec_ports_path"] if model_info.get("rec_ports_path") else None
            logger.info("Load recognition model (%s)", credit)
            self.rec_dict[credit] = load_session(hmm_rec_path, self.weight_manager, ports_path=ports_path, tcim=tcim)

        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - t0)

    def recognize(self, image) -> dict:
        return self.recognize_batch([image])[0]

    def recognize_batch(self, images: List) -> List[dict]:
        if not images:
            return []
        preprocessed_items = [self.preprocessor(image) for image in images]
        results = [None] * len(preprocessed_items)
        bucket_groups = {}
        for index, preprocessed in enumerate(preprocessed_items):
            bucket_groups.setdefault(preprocessed.bucket_width, []).append((index, preprocessed))

        for bucket_width, group in bucket_groups.items():
            credit = PPOCRv6RecCredit(image_width=bucket_width, image_height=self.image_height)
            if credit not in self.rec_dict:
                raise ValueError(f"No recognition model loaded for bucket {credit}")

            session = self.rec_dict[credit]
            for start in range(0, len(group), self.batch_size):
                chunk = group[start : start + self.batch_size]
                real_count = len(chunk)
                pixel_values = [item.pixel_values for _, item in chunk]
                if real_count < self.batch_size:
                    pad_shape = pixel_values[0].shape
                    for _ in range(self.batch_size - real_count):
                        pixel_values.append(np.zeros(pad_shape, dtype=np.float32))
                batch_pixel_values = np.concatenate(pixel_values, axis=0).astype(np.float32, copy=False)

                if session.has_input(self.input_name) and session.has_output(self.output_name):
                    probs = session.run_named({self.input_name: batch_pixel_values})[self.output_name].numpy()
                else:
                    outputs = [output.numpy() for output in session.forward([batch_pixel_values])]
                    probs = self._select_output(session, outputs)
                decoded = self.decoder.greedy_decode_batch(probs)[:real_count]

                for (original_index, preprocessed), (rec_text, rec_score) in zip(chunk, decoded):
                    results[original_index] = {
                        "rec_text": rec_text,
                        "rec_score": rec_score,
                        "bucket_width": preprocessed.bucket_width,
                        "resized_width": preprocessed.resized_width,
                        "original_size": list(preprocessed.original_size),
                    }

        return results

    def _select_output(self, session: HmSession, outputs: List[np.ndarray]) -> np.ndarray:
        for output_idx in range(session.get_num_outputs()):
            if session.get_output_name(output_idx) == self.output_name:
                return outputs[output_idx]
        return outputs[0]
