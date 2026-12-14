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

    from tiiny_example.embedding.qwen3_vl_embedding.model import Qwen3VLEmbeddingModel

    images = []
    for path in args.image_path:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    with Qwen3VLEmbeddingModel(args.model_dir) as model:
        t0 = time.perf_counter()
        query = model.encode(args.query)
        document = model.encode(args.document, images)
        similarity = model.similarity(query, document)
    elapsed = time.perf_counter() - t0

    result = {
        "query_shape": list(query.shape),
        "document_shape": list(document.shape),
        "norm": document.norm().item(),
        "similarity": similarity.tolist(),
    }
    print(json.dumps(result, indent=2))
    logger.info("Encoded query and document (%d images) in %.2fs", len(images), elapsed)


if __name__ == "__main__":
    main()
