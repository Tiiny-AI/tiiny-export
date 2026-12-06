"""Single-image reference demo for Unlimited-OCR via HuggingFace Transformers."""

from __future__ import annotations

import argparse
import time

import torch

from tiiny_example.common.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-image Unlimited-OCR reference inference")
    parser.add_argument("--model-dir", required=True, help="Local model directory or HuggingFace repo ID")
    parser.add_argument("--image-path", required=True, help="Path to the input image")
    parser.add_argument("--prompt", default="<image>document parsing.", help="Prompt text")
    parser.add_argument("--output", default=None, help="Optional output directory to save results")
    parser.add_argument("--max-new-tokens", type=int, default=32768, help="Maximum sequence length")
    parser.add_argument("--base-size", type=int, default=1024, help="Global view image size")
    parser.add_argument("--image-size", type=int, default=640, help="Local crop image size")
    parser.add_argument("--no-crop-mode", action="store_true", help="Disable crop mode (use base config)")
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

    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    model = model.eval()
    logger.info("Loaded Unlimited-OCR reference model from %s in %.2fs", args.model_dir, time.perf_counter() - t0)

    # Single image supports two configs: gundam or base
    # gundam: base_size=1024, image_size=640, crop_mode=True
    # base: base_size=1024, image_size=1024, crop_mode=False
    infer_t0 = time.perf_counter()
    result = model.infer(
        tokenizer,
        prompt=args.prompt,
        image_file=args.image_path,
        output_path=args.output or "",
        base_size=args.base_size,
        image_size=args.image_size,
        crop_mode=not args.no_crop_mode,
        max_length=args.max_new_tokens,
        no_repeat_ngram_size=35,
        ngram_window=128,
        save_results=bool(args.output),
    )
    if result is not None:
        print(result)
    if args.output:
        logger.info("Saved output to %s", args.output)
    logger.info("Completed inference in %.2fs", time.perf_counter() - infer_t0)


if __name__ == "__main__":
    main()
