import time

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import parse_args, save_image
from .model import QwenImage21Model


def main():
    args = parse_args(QwenImage21Model.__doc__, images=True)
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    model = QwenImage21Model(args.model_dir)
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
