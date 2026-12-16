import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_audio
from .model import VibeVoiceModel


def main() -> None:
    args = parse_args(
        VibeVoiceModel.__doc__,
        ref_audio=True,
        guidance_scale=True,
        max_tokens=True,
        default_output="output/vibevoice.wav",
    )
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with VibeVoiceModel(args.model_dir) as model:
        start = time.perf_counter()
        waveform, sample_rate = model.generate(
            args.text,
            ref_audio=args.ref_audio,
            guidance_scale=args.guidance_scale,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        save_audio(waveform, sample_rate, args.output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
