import argparse
import json
import time

from tiiny_example.common.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode queries and passages with Nemotron")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--document", action="append", required=True)
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    from tiiny_example.embedding.nemotron_3_embedding.model import (
        Nemotron3EmbeddingModel,
    )

    with Nemotron3EmbeddingModel(args.model_dir) as model:
        t0 = time.perf_counter()
        queries = model.encode(args.query, mode="query")
        documents = model.encode(args.document)
        similarity = model.similarity(queries, documents)
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "query_shape": list(queries.shape),
                "document_shape": list(documents.shape),
                "norms": queries.norm(dim=-1).tolist(),
                "similarity": similarity.tolist(),
            },
            indent=2,
        )
    )
    logger.info("Encoded %d queries and %d documents in %.2fs", len(args.query), len(args.document), elapsed)


if __name__ == "__main__":
    main()
