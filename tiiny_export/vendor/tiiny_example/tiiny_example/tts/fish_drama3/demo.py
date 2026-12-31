"""Synthesize speech with a packaged Fish Audio Drama 3 model on XH2."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from tiiny_example.common.logging import get_logger, setup_logging

from ..common.demo import save_audio
from .model import FishDrama3, Sampling, load_reference


def _read_text_file(path: str) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Expected a UTF-8 text file: {path}") from exc
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"Cannot read {path}: {exc}") from exc
    if not text.strip():
        raise argparse.ArgumentTypeError(f"Empty text file: {path}")
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to synthesize")
    source.add_argument(
        "--text-file", dest="text", type=_read_text_file, metavar="PATH", help="UTF-8 text to synthesize"
    )

    parser.add_argument("--output", type=Path, help="WAV path (default: output/fish_drama3.wav unless saving codes)")
    parser.add_argument("--output-dir", type=Path, help="Save codes_<index>.npy here. Add --output to also write WAV.")
    parser.add_argument("--merge-codes", action="store_true", help="Decode all chunks together, as in the Fish CLI")
    parser.add_argument("--prompt-audio", "--ref-audio", type=Path, action="append", default=[])
    parser.add_argument("--prompt-tokens", type=Path, action="append", default=[])
    parser.add_argument("--prompt-text", "--ref-text", action="append", default=[])
    parser.add_argument("--log-level", default="INFO", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--single-chunk", action="store_true")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", "--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--reference-sampling", action="store_true")
    parser.add_argument("--reference-sampling-fallback", choices=("argmax", "ras"), default="argmax")
    parser.add_argument("--epsilon-cutoff", type=float)
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if not args.text.strip():
        parser.error("Text must not be empty")
    if len(args.prompt_text) != len(args.prompt_audio or args.prompt_tokens) or any(
        not text.strip() for text in args.prompt_text
    ):
        parser.error("Each reference recording or code file requires one nonempty transcript")
    if args.output is None and args.output_dir is None:
        args.output = Path("output/fish_drama3.wav")
    if args.output and args.output.suffix.lower() != ".wav":
        parser.error("--output must be a WAV file")
    return args


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = get_logger(__name__)
    sampling = Sampling(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        epsilon_cutoff=args.epsilon_cutoff,
        reference_sampling=args.reference_sampling_fallback if args.reference_sampling else None,
    )
    generator = torch.Generator().manual_seed(args.seed)
    torch.set_num_threads(1)
    with FishDrama3(args.model_dir) as model:
        if args.prompt_audio:
            tokens = [model.encoder.encode(load_reference(path, model.sample_rate)) for path in args.prompt_audio]
        else:
            tokens = [torch.from_numpy(np.load(path, allow_pickle=False)) for path in args.prompt_tokens]
        references = list(zip(args.prompt_text, tokens, strict=True))
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(args.num_samples):
            start = time.perf_counter()
            prompts = model.prepare(args.text, references, single_chunk=args.single_chunk)
            chunks = model.generate(prompts, sampling=sampling, generator=generator, max_new_tokens=args.max_new_tokens)
            if args.merge_codes or args.output_dir:
                chunks = list(chunks)
                codes = torch.cat(chunks, dim=1)
                if args.merge_codes:
                    chunks = [codes]
                if args.output_dir:
                    path = args.output_dir / f"codes_{index}.npy"
                    np.save(path, codes.numpy())
                    logger.info("Saved %d frames to %s", codes.shape[1], path)
            if args.output:
                waveform = torch.cat([model.decoder.decode(chunk) for chunk in chunks])
                output = args.output if args.num_samples == 1 else args.output.with_stem(f"{args.output.stem}_{index}")
                save_audio(waveform, model.sample_rate, output, time.perf_counter() - start, logger=logger)


if __name__ == "__main__":
    main()
