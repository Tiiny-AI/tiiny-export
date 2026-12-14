"""Run text or image inference with the exported Gemma4 E2B/E4B graphs."""

from __future__ import annotations

import argparse

from PIL import Image

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.llm.common.cli import add_generation_arguments, generation_kwargs, report_generation
from tiiny_example.llm.gemma4_e.model import Gemma4EModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text, optionally with an image")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", help="Optional image path (one image per request)")
    parser.add_argument("--prompt", default=None, help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    add_generation_arguments(parser)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    prompt = args.prompt
    if prompt is None:
        prompt = "Please describe the image." if args.image_path else "Introduce yourself in a few sentences."
    with Gemma4EModel(args.model_dir) as model:
        if args.image_path:
            with Image.open(args.image_path) as image:
                images = [image.convert("RGB")]
            response, stats = model.generate_images(
                prompt,
                images,
                **generation_kwargs(args),
            )
        else:
            response, stats = model.generate(
                prompt,
                **generation_kwargs(args),
            )

    report_generation(logger, response, stats, args.output)


if __name__ == "__main__":
    main()
