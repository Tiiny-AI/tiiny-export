"""Component ABIs and manifest-driven VibeVoice package configuration."""

import json
from pathlib import Path

from .specs import (
    DIFFUSION_STEPS,
    LANGUAGE_CONTEXT_LENGTH,
    LANGUAGE_PREFILL_LENGTHS,
    NPU_COMPONENTS,
    SPEECH_TOKEN_IDS,
    has_convolution_state,
)


def _package_path(path, root):
    artifact = Path(path)
    artifact = artifact if artifact.is_absolute() else root / artifact
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    return artifact.resolve().relative_to(root).as_posix()


def build_config(registry, output_dir):
    """Build a relocatable package config from active artifacts and exported ABIs."""
    root = Path(output_dir).resolve()
    components = {}
    for name in NPU_COMPONENTS:
        key = DIFFUSION_STEPS if name == "diffusion_sampler" else 1
        path = registry.get_hmm(name, key)
        if not path:
            raise ValueError(f"Missing HMM: {name}[{key}]")
        components[name] = {"hmm": _package_path(path, root)}
        if name == "diffusion_sampler":
            components[name]["steps"] = key
    prefills = {}
    for length in LANGUAGE_PREFILL_LENGTHS:
        prefill = registry.get_hmm("language_model", length)
        if not prefill:
            raise ValueError(f"Missing HMM: language_model[{length}]")
        prefills[str(length)] = _package_path(prefill, root)
    components["language_model"]["prefill_hmm"] = prefills
    cfg2_hmm = registry.get_hmm("language_model", "cfg2")
    if cfg2_hmm:
        components["language_model"]["cfg2_hmm"] = _package_path(cfg2_hmm, root)
    components["language_model"]["logit_token_ids"] = list(SPEECH_TOKEN_IDS)
    for name, component in components.items():
        if has_convolution_state(name):
            state = json.loads((root / "metadata" / f"{name}.json").read_text())["state_shapes"]
            if not state or any(len(shape) != 3 or shape[0] != 1 or any(n <= 0 for n in shape) for shape in state):
                raise ValueError(f"Invalid streaming state shapes: {name}")
            component["state_shapes"] = state
    assets = {
        "token_embedding": "embeddings.safetensors",
        "tokenizer": "tokenizer",
        "model_config": "metadata/config.json",
        "processor_config": "metadata/preprocessor_config.json",
        "latent_normalization": "metadata/latent_normalization.json",
        "special_tokens": "metadata/special_tokens.json",
    }
    for name, path in assets.items():
        asset = root / path
        if name == "tokenizer":
            asset /= "tokenizer.json"
        if not asset.is_file():
            raise FileNotFoundError(asset)
    special = json.loads((root / assets["special_tokens"]).read_text())
    tokens = tuple(special[name] for name in ("speech_start_id", "speech_end_id", "speech_diffusion_id", "eos_id"))
    if tokens != SPEECH_TOKEN_IDS:
        raise ValueError("Tokenizer special tokens disagree with the exported speech projection")
    result = dict(
        model_type="vibevoice_1.5b",
        model_family="vibevoice",
        model_name="VibeVoice-1.5B",
        components=components,
        assets=assets,
        sample_rate=24000,
        samples_per_frame=3200,
        execution=dict(language_cache_capacity=LANGUAGE_CONTEXT_LENGTH),
    )
    weight_manifests = registry.get_weight_manifests(tuple(components))
    if weight_manifests:
        for package in registry.get_weight_packages().values():
            for path in package.values():
                _package_path(path, root)
        result["weight_manifests"] = {name: _package_path(path, root) for name, path in weight_manifests.items()}
    return result
