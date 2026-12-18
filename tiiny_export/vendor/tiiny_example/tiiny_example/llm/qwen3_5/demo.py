"""Run text or image inference with the exported qwen3_5 graphs."""

from __future__ import annotations

import argparse

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.llm.common.cli import add_generation_arguments, generation_kwargs, report_generation
from tiiny_example.llm.qwen3_5.model import Qwen3_5Model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text, optionally with an image")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument(
        "--image-path", action="append", default=[], help="Optional image path; repeat for multiple images"
    )
    parser.add_argument("--prompt", default=None, help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="Disable MTP speculative decoding even when the package includes MTP graphs",
    )
    add_generation_arguments(parser)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    prompt = args.prompt
    if prompt is None:
        prompt = "Please describe the image." if args.image_path else "Introduce yourself in a few sentences."
    use_mtp = not args.no_mtp
    with Qwen3_5Model(args.model_dir) as model:
        if args.image_path:
            images = []
            for path in args.image_path:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            response, stats = model.generate_images(
                prompt,
                images,
                **generation_kwargs(args),
                use_mtp=use_mtp,
            )
        else:
            response, stats = model.generate(
                prompt,
                **generation_kwargs(args),
                use_mtp=use_mtp,
            )

    report_generation(logger, response, stats, args.output)
    if "verify_steps" in stats:
        logger.info(
            "MTP: verify_steps=%d draft_tokens=%d accepted=%d acceptance_rate=%.1f%% avg_accepted=%.2f/round",
            stats["verify_steps"],
            stats["draft_tokens_total"],
            stats["accepted_drafts_total"],
            stats["acceptance_rate"] * 100.0,
            stats["avg_accepted_per_round"],
        )


if __name__ == "__main__":
    main()
