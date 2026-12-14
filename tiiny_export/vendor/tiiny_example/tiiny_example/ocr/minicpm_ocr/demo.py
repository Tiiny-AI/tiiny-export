"""Command-line demo for an exported MiniCPM-OCR package."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.ocr.minicpm_ocr.model import MiniCPMOcrModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MiniCPM-OCR Tiiny package")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", action="append", required=True, help="Image path; repeat for multiple images")
    parser.add_argument("--prompt", default="Text Recognition:", help="OCR prompt instruction")
    parser.add_argument("--output", default=None, help="Optional output file path")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty")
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

    images = []
    for path in args.image_path:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    sampler = None
    if any(v is not None for v in (args.temperature, args.top_k, args.top_p, args.repetition_penalty)):
        sampler = Sampler(
            temperature=args.temperature if args.temperature is not None else 1.0,
            top_k=args.top_k if args.top_k is not None else 0,
            top_p=args.top_p if args.top_p is not None else 1.0,
            repetition_penalty=args.repetition_penalty if args.repetition_penalty is not None else 1.0,
        )

    with MiniCPMOcrModel(args.model_dir) as model:
        t0 = time.perf_counter()
        text = model.generate(images, args.prompt, max_out_len=args.max_new_tokens, sampler=sampler)
    elapsed = time.perf_counter() - t0

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        logger.info("Saved output to %s", out_path)
    else:
        print(text)
    logger.info("Completed inference in %.2fs", elapsed)


if __name__ == "__main__":
    main()
