import json
from pathlib import Path

from transformers import AutoTokenizer


def build_tokenizer_from_dir(hf_model_dir: str | Path):
    directory = Path(hf_model_dir)
    try:
        return AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    except (OSError, ValueError):
        path = directory / "tokenizer_config.json"
        config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        backend = config.get("tokenizer_class")
        # Text-only packages can retain an auto_map for an omitted multimodal processor.
        if backend == "TokenizersBackend" and (directory / "tokenizer.json").is_file():
            from transformers import TokenizersBackend

            return TokenizersBackend.from_pretrained(directory, local_files_only=True)
        if backend != "MistralCommonBackend" and not (directory / "tekken.json").is_file():
            raise
        from transformers.utils import is_mistral_common_available

        if not is_mistral_common_available():
            raise ImportError("Install mistral-common to use this tokenizer") from None
        from .mistral import MistralCommonBackend

        return MistralCommonBackend.from_pretrained(directory, trust_remote_code=True)
