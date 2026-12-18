"""CLI demo for Parakeet-TDT-0.6B-v3 Craft exports."""

import time

from tiiny_example.asr.common.demo import parse_args, print_result
from tiiny_example.common.logging import get_logger, setup_logging

from .model import ParakeetTDTModel


def main() -> None:
    args = parse_args(ParakeetTDTModel.__doc__, default_max_tokens=1024)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with ParakeetTDTModel(args.model_dir) as model:
        start = time.perf_counter()
        text, audio_seconds = model.transcribe(args.audio)
        print_result(text, time.perf_counter() - start, audio_seconds=audio_seconds, logger=logger)


if __name__ == "__main__":
    main()
