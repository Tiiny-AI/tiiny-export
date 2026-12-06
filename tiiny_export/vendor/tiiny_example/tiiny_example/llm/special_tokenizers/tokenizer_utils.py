from pathlib import Path

from transformers import AutoTokenizer


def build_tokenizer_from_dir(hf_model_dir: str | Path):
    try:
        return AutoTokenizer.from_pretrained(hf_model_dir, trust_remote_code=True)
    except (OSError, ValueError):
        # Only Ministral packages require this optional tokenizer backend.
        from .mistral import MistralCommonBackend

        return MistralCommonBackend.from_pretrained(hf_model_dir, trust_remote_code=True)
