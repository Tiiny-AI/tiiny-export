import argparse
from logging import Logger
from pathlib import Path
from typing import Any


def add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy decoding)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 disables)")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling probability threshold")
    parser.add_argument("--min-p", type=float, default=0.0, help="Min-p probability threshold relative to top token")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (1.0 disables)")
    parser.add_argument("--presence-penalty", type=float, default=0.0, help="Presence penalty (0.0 disables)")
    parser.add_argument("--frequency-penalty", type=float, default=0.0, help="Frequency penalty (0.0 disables)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible sampling")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )


def generation_kwargs(args: argparse.Namespace) -> dict[str, int | float | None]:
    return {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "frequency_penalty": args.frequency_penalty,
        "seed": args.seed,
    }


def report_generation(
    logger: Logger, response: str, stats: dict[str, Any], output: str | None, *, streamed: bool = False
) -> None:
    if output:
        output_path = Path(output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(response, encoding="utf-8")
        logger.info("Saved output to %s", output_path)
    else:
        print("" if streamed else response)

    vision = f" vision={stats['vision_seconds']:.2f}s" if "vision_seconds" in stats else ""
    logger.info(
        "Stats: prompt_tokens=%d generated_tokens=%d%s prefill=%.2fs (%.2f tok/s) "
        "decode=%.2fs (%.2f tok/s) total=%.2fs",
        stats["prompt_tokens"],
        stats["generated_tokens"],
        vision,
        stats["prefill_seconds"],
        stats["prefill_tps"],
        stats["decode_seconds"],
        stats["decode_tps"],
        stats["total_seconds"],
    )
