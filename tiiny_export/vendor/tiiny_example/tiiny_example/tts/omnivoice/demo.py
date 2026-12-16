import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_audio
from .model import OmniVoiceModel


def main() -> None:
    args = parse_args(
        OmniVoiceModel.__doc__,
        ref_audio=True,
        ref_text=True,
        instruct=True,
        language=True,
        steps=True,
        guidance_scale=True,
        default_output="output/omnivoice.wav",
    )
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    with OmniVoiceModel(args.model_dir) as model:
        start = time.perf_counter()
        waveform, sample_rate = model.generate(
            args.text,
            language=args.language,
            instruct=args.instruct,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
        )
        save_audio(waveform, sample_rate, args.output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
