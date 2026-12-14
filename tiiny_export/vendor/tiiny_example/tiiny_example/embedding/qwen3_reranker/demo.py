import argparse
import json
import time

from tiiny_example.common.logging import get_logger, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and rank documents for one query")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--document", action="append", required=True)
    parser.add_argument(
        "--instruction",
        default="Given a web search query, retrieve relevant passages that answer the query",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = get_logger(__name__)

    from tiiny_example.embedding.qwen3_reranker.model import Qwen3RerankerModel

    with Qwen3RerankerModel(args.model_dir) as model:
        t0 = time.perf_counter()
        scores = model.score(args.query, args.document, args.instruction)
    elapsed = time.perf_counter() - t0

    ranking = sorted(range(len(args.document)), key=lambda index: float(scores[index]), reverse=True)
    print(
        json.dumps(
            {
                "scores": scores.tolist(),
                "ranking": [
                    {
                        "index": index,
                        "document": args.document[index],
                        "score": float(scores[index]),
                    }
                    for index in ranking
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    logger.info("Scored %d documents in %.2fs", len(args.document), elapsed)


if __name__ == "__main__":
    main()
