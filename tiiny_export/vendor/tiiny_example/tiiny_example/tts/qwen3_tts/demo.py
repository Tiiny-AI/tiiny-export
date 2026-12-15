import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_audio
from .model import Qwen3TTSModel


def main() -> None:
    args = parse_args(
        Qwen3TTSModel.__doc__,
        voice=True,
        ref_audio=True,
        instruct=True,
        language=True,
        max_tokens=True,
        default_output="output/qwen3_tts.wav",
    )
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with Qwen3TTSModel(args.model_dir) as model:
        start = time.perf_counter()
        waveform, sample_rate = model.generate(
            args.text,
            language=args.language,
            voice=args.voice,
            instruct=args.instruct,
            ref_audio=args.ref_audio,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        save_audio(waveform, sample_rate, args.output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
