"""Command-line demo for Unlimited-OCR document parsing."""

from __future__ import annotations

import argparse
import os
import time

from tiiny_example.common.logging import get_logger, setup_logging
from tiiny_example.common.sampler import Sampler
from tiiny_example.ocr.unlimited_ocr.model import UnlimitedOCRModel


def _is_pdf(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".pdf"


def _pdf_to_images(pdf_path: str, dpi: int = 300) -> list[str]:
    import tempfile

    import fitz

    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    for i, page in enumerate(doc):
        out = os.path.join(tmp_dir, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out)
        paths.append(out)
    doc.close()
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unlimited-OCR document parsing on an image or PDF")
    parser.add_argument("--model-dir", required=True, help="Path to the exported runtime package directory")
    parser.add_argument("--image-path", required=True, help="Input image or PDF path")
    parser.add_argument("--prompt", default="<image>document parsing.", help="Prompt text")
    parser.add_argument("--output", default=None, help="Optional output directory to save result.md and box overlays")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=-1,
        help="Maximum generated tokens (-1 uses remaining context)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature; 0 means greedy")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling; 0 disables")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty")
    parser.add_argument("--stream", action="store_true", help="Stream generated text deltas to stdout")
    parser.add_argument(
        "--max-image-tokens",
        type=int,
        default=None,
        help="Cap on image tokens, on top of the context budget; lowers the crop tile count to fit",
    )
    parser.add_argument(
        "--no-shrink-to-fit",
        action="store_true",
        help="Fail instead of lowering the crop tile count when the image would overflow the context",
    )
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

    with UnlimitedOCRModel(args.model_dir) as model:
        sampler = None
        if args.temperature > 0 or args.top_k > 0 or args.top_p < 1.0 or args.repetition_penalty != 1.0:
            sampler = Sampler(
                temperature=args.temperature if args.temperature > 0 else 1.0,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )

        def stream_delta(text: str) -> None:
            print(text, end="", flush=True)

        t0 = time.perf_counter()
        pdf_input = _is_pdf(args.image_path)
        image_paths = _pdf_to_images(args.image_path) if pdf_input else [args.image_path]
        outputs = []
        markdown_pages = []

        for page_idx, image_path in enumerate(image_paths):
            page_name = f"page_{page_idx + 1:04d}"
            page_output_path = ""
            if args.output:
                page_output_path = os.path.join(args.output, page_name) if pdf_input else args.output
            output = model.infer(
                prompt=args.prompt,
                image_file=image_path,
                max_out_len=args.max_new_tokens,
                sampler=sampler,
                stream_callback=stream_delta if args.stream else None,
                output_path=page_output_path,
                save_results=bool(args.output),
                max_image_tokens=args.max_image_tokens,
                shrink_to_fit=not args.no_shrink_to_fit,
            )
            outputs.append(output)

            if pdf_input and page_output_path:
                result_path = os.path.join(page_output_path, "result.md")
                if os.path.exists(result_path):
                    with open(result_path, "r", encoding="utf-8") as result_file:
                        markdown = result_file.read().replace("![](images/", f"![]({page_name}/images/")
                    markdown_pages.append(f"# {page_name}\n\n{markdown}")

    if pdf_input and args.output and markdown_pages:
        os.makedirs(args.output, exist_ok=True)
        with open(os.path.join(args.output, "result.md"), "w", encoding="utf-8") as result_file:
            result_file.write("\n\n".join(markdown_pages))

    elapsed = time.perf_counter() - t0
    if args.stream:
        print()
    else:
        print("\n\n".join(outputs))
    if args.output:
        logger.info("Saved output to %s", args.output)
    logger.info("Completed inference in %.2fs", elapsed)


if __name__ == "__main__":
    main()
