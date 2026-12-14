"""Command-line demo for an exported Unlimited-SVG Craft package."""

from __future__ import annotations

import argparse
from pathlib import Path

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.ocr.unlimited_svg.model import DEFAULT_PROMPT, UnlimitedSVGModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Unlimited-SVG image-to-SVG demo")
    parser.add_argument("--model-dir", required=True, help="Path to the exported Unlimited-SVG package")
    parser.add_argument("--image-path", required=True, help="Path to the input raster image")
    parser.add_argument("--output", default=None, help="Optional output .svg file path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt containing '<image>'")
    parser.add_argument("--image-size", type=int, default=None, help="Vision profile size (default: 2048)")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="Maximum generated tokens")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top-k", type=int, default=1, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus sampling")
    parser.add_argument("--raw", action="store_true", help="Output raw decoded text instead of extracted <svg>")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    with UnlimitedSVGModel(args.model_dir) as model:
        svg_or_raw, raw_text, stats = model.generate(
            args.image_path,
            prompt=args.prompt,
            image_size=args.image_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    output_text = raw_text if args.raw else svg_or_raw
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        logger.info("Saved output to %s", out_path)
    else:
        print(output_text)
    logger.info(
        "Stats: prompt=%d generated=%d has_svg=%s vision=%.2fs prefill=%.2fs (%.2f tok/s) "
        "decode=%.2fs (%.2f tok/s) total=%.2fs",
        stats["prompt_tokens"],
        stats["generated_tokens"],
        stats["has_svg"],
        stats["vision_seconds"],
        stats["prefill_seconds"],
        stats["prefill_tps"],
        stats["decode_seconds"],
        stats["decode_tps"],
        stats["total_seconds"],
    )


if __name__ == "__main__":
    main()
