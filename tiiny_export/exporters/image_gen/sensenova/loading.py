from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open


def load_prefixed_safetensors_state(
    model_dir: str | Path,
    *,
    source_prefix: str,
) -> dict[str, object]:
    """Load one checkpoint submodule without materialising the 35 GB model."""
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as handle:
            weight_map = json.load(handle)["weight_map"]
    else:
        single = root / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"SenseNova safetensors index not found: {index_path}")
        with safe_open(single, framework="pt", device="cpu") as shard:
            weight_map = {key: single.name for key in shard.keys()}

    shard_keys: dict[str, list[str]] = defaultdict(list)
    for key, shard_name in weight_map.items():
        if key.startswith(source_prefix):
            shard_keys[shard_name].append(key)
    if not shard_keys:
        raise KeyError(f"No checkpoint weights found under prefix {source_prefix!r}")

    state = {}
    for shard_name, keys in shard_keys.items():
        with safe_open(root / shard_name, framework="pt", device="cpu") as shard:
            for source_key in keys:
                state[source_key.removeprefix(source_prefix)] = shard.get_tensor(source_key)
    return state


def load_generation_vision_model(model_dir: str | Path):
    from tiiny_export.exporters.image_gen.sensenova.native.models.neo_unify import (
        NEOChatConfig,
        NEOVisionModel,
    )

    config = NEOChatConfig.from_pretrained(model_dir)
    model = NEOVisionModel(config.vision_config)
    state = load_prefixed_safetensors_state(
        model_dir,
        source_prefix="fm_modules.vision_model_mot_gen.",
    )
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Failed to load SenseNova generation vision model: missing={missing}, unexpected={unexpected}"
        )
    return model.eval()


def load_reference_vision_model(model_dir: str | Path):
    """Load the native (non-MoT) vision branch used by image-conditioned prefix.

    SenseNova keeps a separate ``vision_model`` for understanding/reference
    images and ``vision_model_mot_gen`` for the denoising loop.  They have the
    same tensor interface but different checkpoint prefixes and weights.
    """
    from tiiny_export.exporters.image_gen.sensenova.native.models.neo_unify import (
        NEOChatConfig,
        NEOVisionModel,
    )

    config = NEOChatConfig.from_pretrained(model_dir)
    model = NEOVisionModel(config.vision_config)
    state = load_prefixed_safetensors_state(
        model_dir,
        source_prefix="vision_model.",
    )
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Failed to load SenseNova reference vision model: missing={missing}, unexpected={unexpected}"
        )
    return model.eval()
