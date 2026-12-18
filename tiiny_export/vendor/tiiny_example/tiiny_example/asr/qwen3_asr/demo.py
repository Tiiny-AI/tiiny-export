"""CLI demo for Qwen3-ASR and Qwen3-ForcedAligner Craft exports."""

import time

from tiiny_example.asr.common.demo import parse_args, print_result
from tiiny_example.common.logging import get_logger, setup_logging

from .model import Qwen3ASRModel


def main() -> None:
    args = parse_args(Qwen3ASRModel.__doc__, language=True, prompt=True)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with Qwen3ASRModel(args.model_dir) as model:
        start = time.perf_counter()
        text, audio_seconds = model.transcribe(
            args.audio,
            language=args.language,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        print_result(text, time.perf_counter() - start, audio_seconds=audio_seconds, logger=logger)


if __name__ == "__main__":
    main()
