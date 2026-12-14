"""Run gpt-oss-style packages: python -m tiiny_example.llm.sliding_window.demo."""

from __future__ import annotations

import argparse

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.llm.common.cli import add_generation_arguments, generation_kwargs, report_generation
from tiiny_example.llm.sliding_window.model import SlidingLLMModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a sliding-window attention mask")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--prompt", default="Introduce yourself in a few sentences.", help="Input text prompt")
    parser.add_argument("--output", default=None, help="Optional output file path to write the generated text")
    add_generation_arguments(parser)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    with SlidingLLMModel(args.model_dir) as model:
        response, stats = model.generate(
            args.prompt,
            **generation_kwargs(args),
        )
    report_generation(logger, response, stats, args.output)


if __name__ == "__main__":
    main()
