"""Command-line demo for the Qwen3-VL dense/MoE runtime package."""

from __future__ import annotations

import argparse

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.llm.common.cli import add_generation_arguments, report_generation
from tiiny_example.llm.qwen3_vl.model import Qwen3VLModel, write_stream_delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Qwen3-VL dense/MoE Tiiny package")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", action="append", default=[], help="Image path; repeat for multiple images")
    parser.add_argument("--prompt", default=None, help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    add_generation_arguments(parser)
    parser.add_argument("--stop", action="append", default=None, help="Stop text; repeat for multiple stop strings")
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

    with Qwen3VLModel(args.model_dir) as model:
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
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        response, stats = model.chat(
            conversations,
            max_new_tokens=args.max_new_tokens,
            sampler=sampler,
            stream_callback=None if args.output else write_stream_delta,
            stop=args.stop,
        )
    report_generation(logger, response, stats, args.output, streamed=True)


if __name__ == "__main__":
    main()
