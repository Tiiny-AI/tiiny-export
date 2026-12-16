"""Minimal runtime config from active graphs, component weights and converted voice prompts."""

import json
from pathlib import Path

from tiiny_export.exporters.tts.vibevoice.config_builder import _package_path

from .specs import CACHE_CAPACITY, DIFFUSION_STEPS, MODEL_TYPE, REPLAY_WINDOW, SPEECH_WINDOW, TEXT_WINDOW


def build_config(registry, output_dir):
    root = Path(output_dir).resolve()
    components = {}
    for name in ("text_model", "tts_model", "diffusion_sampler", "acoustic_connector", "acoustic_decoder"):
        key = DIFFUSION_STEPS if name == "diffusion_sampler" else 1
        path = registry.get_hmm(name, key)
        if not path:
            raise ValueError(f"Missing HMM: {name}[{key}]")
        spec = {"hmm": _package_path(path, root)}
        if name in ("text_model", "tts_model"):
            prefill = registry.get_hmm(name, TEXT_WINDOW)
            if not prefill:
                raise ValueError(f"Missing HMM: {name}[{TEXT_WINDOW}]")
            spec["prefill_hmm"] = _package_path(prefill, root)
            if name == "tts_model":
                replay = registry.get_hmm("tts_model", REPLAY_WINDOW)
                if replay:
                    spec["replay_hmm"] = _package_path(replay, root)
                cfg2 = registry.get_hmm("tts_model", "cfg2")
                if cfg2:
                    spec["cfg2_hmm"] = _package_path(cfg2, root)
        elif name == "diffusion_sampler":
            spec["steps"] = DIFFUSION_STEPS
        elif name == "acoustic_decoder":
            state = json.loads((root / "metadata/acoustic_decoder.json").read_text())["state_shapes"]
            if not state or any(len(shape) != 3 or shape[0] != 1 or min(shape) <= 0 for shape in state):
                raise ValueError("Invalid acoustic decoder state shapes")
            spec["state_shapes"] = state
        components[name] = spec
    assets = dict(
        embeddings="embeddings.safetensors", tokenizer="tokenizer", latent_normalization="latent_normalization.json"
    )
    for path in (assets["embeddings"], assets["latent_normalization"], "tokenizer/tokenizer.json"):
        _package_path(path, root)
    voices = {path.stem: path.relative_to(root).as_posix() for path in sorted((root / "voices").glob("*.safetensors"))}
    if not voices:
        raise ValueError("Missing converted official voice prompts")
    result = dict(
        model_type=MODEL_TYPE,
        components=components,
        assets=assets,
        voices=voices,
        default_voice="en-Carter_man" if "en-Carter_man" in voices else next(iter(voices)),
        sample_rate=24000,
        samples_per_frame=3200,
        execution=dict(
            cache_capacity=CACHE_CAPACITY,
            text_window=TEXT_WINDOW,
            speech_window=SPEECH_WINDOW,
            voice_cache_format="hmfp8_g32e8",
        ),
    )
    weights = registry.get_weight_manifests(tuple(components))
    if weights:
        for package in registry.get_weight_packages().values():
            for path in package.values():
                _package_path(path, root)
        result["weight_manifests"] = {name: _package_path(path, root) for name, path in weights.items()}
    return result
