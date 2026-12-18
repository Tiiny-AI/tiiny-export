"""CLI demo for Whisper-large-v3-turbo Craft exports."""

import time

from tiiny_example.asr.common.demo import parse_args, print_result
from tiiny_example.common.logging import get_logger, setup_logging

from .model import WhisperModel


def main() -> None:
    args = parse_args(WhisperModel.__doc__, language=True, task=True, timestamps=True, default_max_tokens=448)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with WhisperModel(args.model_dir) as model:
        start = time.perf_counter()
        text, audio_seconds = model.transcribe(
            args.audio,
            language=args.language,
            task=args.task,
            timestamps=args.timestamps,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        print_result(text, time.perf_counter() - start, audio_seconds=audio_seconds, logger=logger)


if __name__ == "__main__":
    main()
