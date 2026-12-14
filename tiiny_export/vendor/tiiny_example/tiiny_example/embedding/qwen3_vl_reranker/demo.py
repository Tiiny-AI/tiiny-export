import argparse
import json
import time

from tiiny_example.common.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run text or image retrieval")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--document", default="")
    parser.add_argument("--image-path", action="append", default=[])
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    from PIL import Image

    from tiiny_example.embedding.qwen3_vl_reranker.model import Qwen3VLRerankerModel

    images = []
    for path in args.image_path:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    with Qwen3VLRerankerModel(args.model_dir) as model:
        t0 = time.perf_counter()
        score = model.score(args.query, args.document, document_images=images)
    elapsed = time.perf_counter() - t0

    result = {"score": float(score)}
    print(json.dumps(result, indent=2))
    logger.info("Scored query/document (%d images) in %.2fs", len(images), elapsed)


if __name__ == "__main__":
    main()
