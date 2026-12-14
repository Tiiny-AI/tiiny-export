"""Command-line demo for the MiniCPM-V 4.5 runtime package."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.ocr.minicpmv4_5.model import MiniCPMV4_5Model


def _stream_callback(text: str) -> None:
    """Print generated text without waiting for the complete response."""
    print(text, flush=True, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MiniCPM-V 4.5 Tiiny package")
    parser.add_argument("--model-dir", required=True, help="Path to the exported package directory")
    parser.add_argument("--image-path", action="append", default=[], help="Image path; repeat for multiple images")
    parser.add_argument("--prompt", default="Please describe the image.", help="User prompt")
    parser.add_argument("--output", default=None, help="Optional output file path")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable thinking output")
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

    content = []
    for image_path in args.image_path:
        with Image.open(image_path) as image:
            content.append({"type": "image", "image": image.convert("RGB")})
    content.append({"type": "text", "text": args.prompt})
    conversations = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]

    with MiniCPMV4_5Model(args.model_dir) as model:
        sampler = None
        if any(value is not None for value in (args.temperature, args.top_k, args.top_p, args.repetition_penalty)):
            generation_config = model.generation_config
            sampler = Sampler(
                temperature=(
                    args.temperature
                    if args.temperature is not None
                    else float(getattr(generation_config, "temperature", 1.0) or 1.0)
                ),
                top_k=(args.top_k if args.top_k is not None else int(getattr(generation_config, "top_k", 0) or 0)),
                top_p=(
                    args.top_p if args.top_p is not None else float(getattr(generation_config, "top_p", 1.0) or 1.0)
                ),
                repetition_penalty=(
                    args.repetition_penalty
                    if args.repetition_penalty is not None
                    else float(getattr(generation_config, "repetition_penalty", 1.0) or 1.0)
                ),
            )

        t0 = time.perf_counter()
        if args.output:
            text = model.chat(
                conversations,
                max_out_len=args.max_new_tokens,
                sampler=sampler,
                stream_callback=None,
                enable_thinking=args.enable_thinking,
            )
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            logger.info("Saved output to %s", out_path)
        else:
            model.chat(
                conversations,
                max_out_len=args.max_new_tokens,
                sampler=sampler,
                stream_callback=_stream_callback,
                enable_thinking=args.enable_thinking,
            )
            print()
    logger.info("Completed inference in %.2fs", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
