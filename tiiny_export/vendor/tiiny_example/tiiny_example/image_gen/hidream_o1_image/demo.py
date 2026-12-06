import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_image
from .model import HiDreamO1ImageModel


def main():
    args = parse_args(HiDreamO1ImageModel.__doc__, images=True, default_size=2048)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    model = HiDreamO1ImageModel(args.model_dir)
    start = time.perf_counter()
    image = model.generate(
        args.prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        images=args.image,
    )
    save_image(image, args.output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
