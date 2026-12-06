import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_image
from .model import StableDiffusion35Model


def main():
    args = parse_args(StableDiffusion35Model.__doc__)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    model = StableDiffusion35Model(args.model_dir)
    start = time.perf_counter()
    image = model.generate(
        args.prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
    )
    save_image(image, args.output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
