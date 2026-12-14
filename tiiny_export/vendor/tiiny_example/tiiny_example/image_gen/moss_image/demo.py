"""Generate a MOSS Image picture by resolution tier and aspect ratio."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tiiny_example.common.logging import get_logger, setup_logging

from .resolution import RESOLUTION_PRESETS, resolve_preset_size
from .tiled_vae import select_vae_tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", help="Text describing the image")
    prompts.add_argument("--prompt-file", type=Path, help="UTF-8 file containing the prompt")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, help="Denoising steps; defaults to the model package")
    parser.add_argument(
        "--resolution",
        type=str.lower,
        choices=tuple(RESOLUTION_PRESETS),
        default="1k",
        help="Resolution tier (default: 1k)",
    )
    ratios = tuple(dict.fromkeys(ratio for sizes in RESOLUTION_PRESETS.values() for ratio in sizes))
    parser.add_argument(
        "--aspect-ratio",
        choices=ratios,
        default="1:1",
        help="Image aspect ratio (default: 1:1); "
        + "; ".join(f"{tier}: {', '.join(sizes)}" for tier, sizes in RESOLUTION_PRESETS.items()),
    )
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument(
        "--vae-tile-size",
        type=int,
        choices=(256, 320, 512, 768),
        help="VAE tile edge in pixels (default: largest tile fitting the image)",
    )
    parser.add_argument("--initial-latents", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("output_moss_image/generation"))
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    args = parser.parse_args()
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    config = json.loads((args.model_dir / "config.json").read_text())
    try:
        width, height = resolve_preset_size(config, args.resolution, args.aspect_ratio)
        vae_tile_size = select_vae_tile(config["vae"], width, height, args.vae_tile_size)
    except ValueError as error:
        parser.error(str(error))
    if args.prompt_file:
        args.prompt = args.prompt_file.read_text(encoding="utf-8").rstrip("\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    from .model import MOSSImageModel

    with MOSSImageModel(args.model_dir) as model:
        initial = np.load(args.initial_latents) if args.initial_latents else None
        started = time.perf_counter()
        image, _ = model.generate(
            args.prompt,
            negative_prompt=args.negative_prompt,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            initial_latents=initial,
            width=width,
            height=height,
            vae_tile_size=vae_tile_size,
        )
    elapsed = time.perf_counter() - started
    output = args.output_dir / "generated.png"
    image.save(output)
    default_guidance = config["sampling"]["guidance_scale"]
    metadata = dict(
        model_dir=str(args.model_dir),
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        steps=config["sampling"]["steps"] if args.steps is None else args.steps,
        guidance_scale=default_guidance if args.guidance_scale is None else args.guidance_scale,
        resolution=args.resolution,
        aspect_ratio=args.aspect_ratio,
        width=width,
        height=height,
        vae_tile_size=vae_tile_size,
        elapsed_seconds=elapsed,
        component_seconds=model.timings,
    )
    (args.output_dir / "result.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    logger.info("Saved %dx%d image to %s in %.2fs", image.width, image.height, output, elapsed)
    print(output.resolve())


if __name__ == "__main__":
    main()
