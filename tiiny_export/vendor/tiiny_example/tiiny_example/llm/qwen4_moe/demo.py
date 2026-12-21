"""CLI demo for Qwen4-MoE Craft packages on Tiiny Pocket."""

from __future__ import annotations

import argparse

from tiiny_example.llm.qwen4_moe.model import Qwen4MoeModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen4-MoE on Tiiny Pocket NPU")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt", default="Write a Python function to merge k sorted linked lists.")
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    with Qwen4MoeModel(args.model_dir) as model:
        if args.image:
            text, stats = model.generate_images(
                args.image,
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=args.enable_thinking,
                temperature=args.temperature,
            )
        else:
            text, stats = model.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=args.enable_thinking,
                temperature=args.temperature,
            )
    print(text)
    print("\n--- stats ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
