"""Generate MiniMax-H3-Image pictures with static HMM graphs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tiiny_example.common.logging import get_logger, setup_logging

from .resolution import RESOLUTION_PRESETS, resolve_preset_size


class _ListResolutionsAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps(RESOLUTION_PRESETS, indent=2))
        parser.exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt",
        default="A small red fox sitting on a moss-covered rock in a sunlit forest.",
    )
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=str.lower, choices=tuple(RESOLUTION_PRESETS), default="1k")
    parser.add_argument("--aspect-ratio", choices=("1:1", "4:3", "3:4", "16:9", "9:16"), default="1:1")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--initial-latents", type=Path, help="Normalized [1,24,H/16,W/16] NumPy array")
    parser.add_argument(
        "--cached-text-features",
        type=Path,
        help="Optional pre-final-norm hidden_states[50] .npy",
    )
    parser.add_argument("--valid-text-tokens", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("output_minimax_h3_image/generation"))
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check selected files without allocating HMM device memory",
    )
    parser.add_argument("--list-resolutions", action=_ListResolutionsAction, help="Print resolution presets and exit")
    args = parser.parse_args()
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be provided together")
    width, height = (
        (args.width, args.height) if args.width is not None else resolve_preset_size(args.resolution, args.aspect_ratio)
    )
    from .model import MiniMaxH3ImageModel, check_package

    if args.check:
        report = check_package(
            args.model_dir,
            width,
            height,
            cached_text=args.cached_text_features is not None,
        )
        print(json.dumps(report, indent=2))
        if not report["ready"]:
            raise SystemExit(1)
        return
    if (args.cached_text_features is None) != (args.valid_text_tokens is None):
        parser.error("--cached-text-features and --valid-text-tokens must be provided together")
    import torch

    torch.set_num_threads(args.threads)
    prompt = args.prompt_file.read_text().rstrip("\n") if args.prompt_file else args.prompt
    initial = np.load(args.initial_latents) if args.initial_latents else None
    cached = np.load(args.cached_text_features) if args.cached_text_features else None
    with MiniMaxH3ImageModel(args.model_dir) as model:
        started = time.perf_counter()
        image, latents = model.generate(
            prompt,
            seed=args.seed,
            width=width,
            height=height,
            initial_latents=initial,
            cached_text_features=cached,
            valid_text_tokens=args.valid_text_tokens,
        )
        elapsed = time.perf_counter() - started
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / "generated.png"
        image.save(output)
        np.save(args.output_dir / "final_latents.npy", latents)
        metadata = dict(
            model.last_result,
            prompt=prompt,
            model_dir=str(args.model_dir),
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
        )
        (args.output_dir / "result.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        logger.info("Saved %dx%d image to %s in %.2fs", image.width, image.height, output, elapsed)
        print(output.resolve())


if __name__ == "__main__":
    main()
