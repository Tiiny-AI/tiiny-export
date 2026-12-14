"""Command-line demo for PP-OCRv6 text recognition."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.ocr.pp_ocrv6.model import PPOCRv6RecModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize an already cropped text image")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", required=True, help="Path to the cropped text image")
    parser.add_argument("--output", default=None, help="Optional output JSON file path")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    with PPOCRv6RecModel(args.model_dir) as model:
        with Image.open(args.image_path) as image:
            rgb_image = image.convert("RGB")
        t0 = time.perf_counter()
        result = model.recognize(rgb_image)
    elapsed = time.perf_counter() - t0

    formatted = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted + "\n", encoding="utf-8")
        logger.info("Saved output to %s", out_path)
    else:
        print(formatted)
    logger.info("Recognized text in %.3fs", elapsed)


if __name__ == "__main__":
    main()
