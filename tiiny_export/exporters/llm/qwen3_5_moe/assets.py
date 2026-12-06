"""Generation metadata shared by the Qwen3.5-MoE export backends."""

import json
from pathlib import Path


def validate_tokenizer_files(model_dir: str) -> None:
    """Require the local tokenizer files needed by a self-contained Qwen3.5-MoE package."""
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (Path(model_dir) / name).is_file():
            raise FileNotFoundError(f"Qwen3.5-MoE runtime package requires {name}")


def write_generation_config(*, output_dir: str, model_name: str, transformers_version: str) -> None:
    """Preserve checkpoint generation settings, or provide the established defaults."""
    path = Path(output_dir) / model_name / "generation_config.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "do_sample": True,
                "top_k": 20,
                "top_p": 0.8,
                "repetition_penalty": 1.0,
                "temperature": 0.7,
                "transformers_version": transformers_version,
            },
            indent=4,
        ),
        encoding="utf-8",
    )
