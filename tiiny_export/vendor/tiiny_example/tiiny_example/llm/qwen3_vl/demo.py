"""Command-line demo for the Qwen3-VL dense/MoE runtime package."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.llm.qwen3_vl.model import Qwen3VLModel, write_stream_delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Qwen3-VL dense/MoE Tiiny package")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", action="append", default=[], help="Image path; repeat for multiple images")
    parser.add_argument("--prompt", default=None, help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy decoding)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 disables)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling probability threshold")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (1.0 disables)")
    parser.add_argument("--stop", action="append", default=None, help="Stop text; repeat for multiple stop strings")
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
    if args.temperature < 0.0:
        parser.error("--temperature must be non-negative")
    if args.top_k < 0:
        parser.error("--top-k must be non-negative")
    if not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be in (0, 1]")
    if args.repetition_penalty <= 0.0:
        parser.error("--repetition-penalty must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    prompt = args.prompt
    if prompt is None:
        prompt = "Please describe the image." if args.image_path else "Introduce yourself in a few sentences."

    model = Qwen3VLModel(args.model_dir)
    content = []
    for image_path in args.image_path:
        with Image.open(image_path) as image:
            content.append({"type": "image", "image": image.convert("RGB")})
    content.append({"type": "text", "text": prompt})
    conversations = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "content": content},
    ]
    sampler = Sampler(
        temperature=1.0 if args.temperature == 0.0 else args.temperature,
        top_k=0 if args.temperature == 0.0 else args.top_k,
        top_p=1.0 if args.temperature == 0.0 else args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    response, stats = model.chat(
        conversations,
        max_new_tokens=args.max_new_tokens,
        sampler=sampler,
        stream_callback=None if args.output else write_stream_delta,
        stop=args.stop,
    )
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(response, encoding="utf-8")
        logger.info("Saved output to %s", output_path)
    else:
        print()

    vision_part = f" vision={stats['vision_seconds']:.2f}s" if stats.get("vision_seconds", 0.0) > 0 else ""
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
