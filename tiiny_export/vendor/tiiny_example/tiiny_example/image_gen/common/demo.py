import argparse
from pathlib import Path

from tiiny_example.common.logging import get_logger


def parse_args(description, *, images=False, default_size=512):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=default_size)
    parser.add_argument("--height", type=int, default=default_size)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="output/image.png")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    if images:
        parser.add_argument(
            "--image",
            action="append",
            default=[],
            help="Reference image; repeat for multiple images",
        )
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    return args


def save_image(image, output, elapsed, logger=None):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    log = logger if logger is not None else get_logger(__name__)
    log.info("Saved %dx%d image to %s in %.2fs", image.width, image.height, output, elapsed)
    print(output)
