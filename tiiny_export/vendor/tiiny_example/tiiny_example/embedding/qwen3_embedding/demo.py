import argparse
import json
import time

from tiiny_example.common.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode queries and documents, then compare cosine similarity")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--document", action="append", required=True)
    parser.add_argument(
        "--instruction",
        default="Given a web search query, retrieve relevant passages that answer the query",
    )
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    from tiiny_example.embedding.qwen3_embedding.model import Qwen3EmbeddingModel

    with Qwen3EmbeddingModel(args.model_dir) as model:
        t0 = time.perf_counter()
        queries = model.encode(
            args.query,
            mode="query",
            normalize=not args.no_normalize,
            instruction=args.instruction,
        )
        documents = model.encode(args.document, normalize=not args.no_normalize)
        similarity = model.similarity(queries, documents)
    elapsed = time.perf_counter() - t0

    print(
        json.dumps(
            {
                "query_shape": list(queries.shape),
                "document_shape": list(documents.shape),
                "query_norms": queries.norm(dim=-1).tolist(),
                "document_norms": documents.norm(dim=-1).tolist(),
                "similarity": similarity.tolist(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    logger.info("Encoded %d queries and %d documents in %.2fs", len(args.query), len(args.document), elapsed)


if __name__ == "__main__":
    main()
