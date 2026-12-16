"""Produce RL embeddings, tokenizer, and NSF weights for Fun-CosyVoice3."""

from __future__ import annotations

import shutil
from pathlib import Path

from safetensors.torch import save_file

from .cpu_onnx import load_state
from .tokenizer import load_tokenizer


def export_assets(model_dir: str | Path, output_dir: str | Path) -> None:
    source, destination = Path(model_dir), Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    state = load_state(model_dir, "llm.rl.pt")
    embeddings = {
        "text": state["llm.model.model.embed_tokens.weight"].half().contiguous(),
        "speech": state["speech_embedding.weight"].half().contiguous(),
    }
    save_file(embeddings, destination / "embeddings.safetensors")
    del state, embeddings

    tokenizer = destination / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    for name in ("config.json", "generation_config.json"):
        shutil.copy2(source / "CosyVoice-BlankEN" / name, tokenizer / name)
    load_tokenizer(model_dir).save_pretrained(tokenizer)

    hift_state = load_state(model_dir, "hift.pt")
    save_file(
        {
            "weight": hift_state["m_source.l_linear.weight"].detach().contiguous(),
            "bias": hift_state["m_source.l_linear.bias"].detach().contiguous(),
        },
        destination / "nsf.safetensors",
    )
    shutil.copy2(source / "cosyvoice3.yaml", destination / "source_cosyvoice3.yaml")
