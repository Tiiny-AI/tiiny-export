"""Generate images with a FLUX.3 Klein text-to-image or reference-editing profile."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tiiny_example.common.logging import get_logger, setup_logging

from .resolution import RESOLUTION_PRESETS, resolve_preset_size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="ABI-v4 FLUX model package directory",
    )
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", help="Override the prompt in the model profile")
    prompt.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        action="append",
        help="Reference image. Repeat in the desired order.",
    )
    parser.add_argument(
        "--resize-references",
        action="store_true",
        help="Align references to 16 pixels for tiled VAE; fit/pad for a single full-frame encoder",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--initial-latents",
        type=Path,
        help="Optional packed initial latents as a .npy file",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument(
        "--resolution",
        type=str.lower,
        choices=tuple(RESOLUTION_PRESETS),
        help="Resolution preset group: 512 or 1k (default: 1k; fixed profiles keep their configured size)",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=tuple(dict.fromkeys(ratio for ratios in RESOLUTION_PRESETS.values() for ratio in ratios)),
        help="Image aspect ratio (default: 1:1); 6:5/5:6 require 512, 8:5/5:8 require 1k",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    torch.set_num_threads(args.threads)
    prompt_text = args.prompt_file.read_text(encoding="utf-8").rstrip("\n") if args.prompt_file else args.prompt
    initial_latents = np.load(args.initial_latents) if args.initial_latents else None
    from .model import Flux3KleinModel

    with Flux3KleinModel(args.model_dir) as model:
        try:
            width, height = resolve_preset_size(model.config, args.resolution, args.aspect_ratio)
        except ValueError as error:
            parser.error(str(error))
        logger.info("Output resolution: %dx%d", width, height)
        started = time.perf_counter()
        image, final = model.generate(
            prompt_text,
            reference_images=args.reference,
            resize_references=args.resize_references,
            seed=args.seed,
            initial_latents=initial_latents,
            steps=args.steps,
            alpha=args.alpha,
            width=width,
            height=height,
            progress=lambda index, total: logger.info("Denoise %d/%d", index, total),
        )
        elapsed = time.perf_counter() - started
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / "generated.png"
        image.save(output)
        np.save(args.output_dir / "final_latents.npy", final.numpy())
        preset = next(
            (
                (tier, ratio)
                for tier, ratios in RESOLUTION_PRESETS.items()
                for ratio, size in ratios.items()
                if size == (width, height)
            ),
            (None, None),
        )
        metadata = {
            "model_dir": str(args.model_dir),
            "prompt": prompt_text or model.config.get("prompt"),
            "resolution": args.resolution or preset[0],
            "aspect_ratio": args.aspect_ratio or preset[1],
            "width": width,
            "height": height,
            "seed": args.seed,
            "steps": args.steps or model.config["steps"],
            "alpha": args.alpha if args.alpha is not None else model.config.get("alpha", 6.93),
            "references": [str(path) for path in (args.reference or [])],
            "elapsed_seconds": elapsed,
            "vae_decode": getattr(model, "last_decode_stats", None),
            "vae_encode": getattr(model, "last_encode_stats", None),
        }
    (args.output_dir / "result.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    logger.info("Saved %dx%d image to %s in %.2fs", image.width, image.height, output, elapsed)
    print(output.resolve())


if __name__ == "__main__":
    main()
