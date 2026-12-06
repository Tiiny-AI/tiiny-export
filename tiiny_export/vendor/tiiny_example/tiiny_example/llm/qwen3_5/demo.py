"""Run text or image inference with the exported qwen3_5 graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.llm.qwen3_5.model import Qwen3_5Model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text, optionally with an image")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument(
        "--image-path", action="append", default=[], help="Optional image path; repeat for multiple images"
    )
    parser.add_argument("--prompt", default=None, help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy decoding)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 disables)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling probability threshold")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (1.0 disables)")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    prompt = args.prompt
    if prompt is None:
        prompt = "Please describe the image." if args.image_path else "Introduce yourself in a few sentences."
    model = Qwen3_5Model(args.model_dir)
    if args.image_path:
        images = []
        for path in args.image_path:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        response, stats = model.generate_images(
            prompt,
            images,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    else:
        response, stats = model.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(response, encoding="utf-8")
        logger.info("Saved output to %s", output_path)
    else:
        print(response)

    vision_part = f" vision={stats['vision_seconds']:.2f}s" if "vision_seconds" in stats else ""
    logger.info(
        "Stats: prompt_tokens=%d generated_tokens=%d%s prefill=%.2fs (%.2f tok/s) "
        "decode=%.2fs (%.2f tok/s) total=%.2fs",
        stats["prompt_tokens"],
        stats["generated_tokens"],
        vision_part,
        stats["prefill_seconds"],
        stats["prefill_tps"],
        stats["decode_seconds"],
        stats["decode_tps"],
        stats["total_seconds"],
    )


if __name__ == "__main__":
    main()
