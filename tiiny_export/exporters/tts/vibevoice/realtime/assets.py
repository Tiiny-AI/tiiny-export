"""Checkpoint embeddings and official voice prompts converted to tensor-only safetensors."""

import hashlib
import json
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from .specs import CACHE_CAPACITY, HIDDEN_SIZE, LANGUAGE_LAYERS, TEXT_KEY_TARGET


VOICE_CACHE_METADATA = {"cache_format": "hmfp8_g32e8", "key_pack_axis": "-1", "value_pack_axis": "-2"}


def _voice_model_output(last_hidden_state, past_key_values, hidden_states=None, attentions=None):
    # Official prompts use both SETITEMS and BUILD on BaseModelOutputWithPast.
    # OrderedDict supports both in the weights-only unpickler.
    return OrderedDict(last_hidden_state=last_hidden_state, past_key_values=past_key_values)


def _voice_metadata(source, scales):
    # A converted prompt is reusable only for the same source prompt and key scaling.
    metadata = {**VOICE_CACHE_METADATA, "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest()}
    if scales is not None:
        metadata["text_key_scale_sha256"] = hashlib.sha256(scales.numpy().tobytes()).hexdigest()
    return metadata


def export_voice(source, target, *, text_key_scales=None):
    from tcim.test_utils.bfp import cast_fp_data_to_act_hmfp_data

    output = (_voice_model_output, "transformers.modeling_outputs.BaseModelOutputWithPast")
    with torch.serialization.safe_globals([output, DynamicCache]):
        prompt = torch.load(source, map_location="cpu", weights_only=True)
    tensors = {"negative_hidden": prompt["neg_tts_lm"]["last_hidden_state"][:, -1:].half().contiguous()}
    for name, source_name, layers in (
        ("text", "lm", LANGUAGE_LAYERS["text_model"]),
        ("tts", "tts_lm", LANGUAGE_LAYERS["tts_model"]),
        ("negative", "neg_tts_lm", LANGUAGE_LAYERS["tts_model"]),
    ):
        cache = prompt[source_name]["past_key_values"]
        keys, values = cache.__dict__.get("key_cache"), cache.__dict__.get("value_cache")
        if keys is None or values is None:
            keys, values = [layer.keys for layer in cache.layers], [layer.values for layer in cache.layers]
        if len(keys) != layers or len(values) != layers:
            raise ValueError(f"Voice prompt has incorrect {name} layer count")
        length = keys[0].shape[2]
        if not 0 < length < CACHE_CAPACITY:
            raise ValueError(f"Voice prompt exceeds {name} context capacity")
        for index, (key, value) in enumerate(zip(keys, values, strict=True)):
            if key.shape != (1, 2, length, 64) or value.shape != key.shape:
                raise ValueError(f"Invalid voice KV shape: {name}[{index}]")
            if name == "text" and text_key_scales is not None:
                # Preset keys have already passed through RoPE. Use the same factors as new keys.
                key = key.float() / text_key_scales[index, :, None, :]
            tensors[f"{name}.key_{index}"] = key.half().contiguous()
            tensors[f"{name}.value_{index}"] = value.half().contiguous()
    if tensors["negative_hidden"].shape != (1, 1, HIDDEN_SIZE) or not all(
        torch.isfinite(value).all() for value in tensors.values()
    ):
        raise ValueError("Invalid or nonfinite voice prompt")
    for name in tuple(tensors):
        if name != "negative_hidden":
            value = tensors[name].numpy()
            axis = -2 if ".value_" in name else -1
            if axis == -2:
                value = np.pad(value, ((0, 0), (0, 0), (0, (-value.shape[2]) % 64), (0, 0)))
            packed = cast_fp_data_to_act_hmfp_data(value, "g32e8", axis, out_dtype=np.int8)
            tensors[name] = torch.from_numpy(np.ascontiguousarray(packed))
    save_file(tensors, target, metadata=_voice_metadata(source, text_key_scales))


def export_voices(model_dir, output_dir, *, text_key_target):
    source, target = Path(model_dir), Path(output_dir) / "voices"
    voices = sorted((source / "voices").glob("*.pt"))
    if not voices:
        raise FileNotFoundError(f"Official voice prompts are required in {source / 'voices'}; see model documentation")
    scales = None
    if text_key_target is not None:
        from .craft.weights import text_key_scale

        with safe_open(source / "model.safetensors", framework="pt") as checkpoint:
            scales = torch.stack(
                [
                    text_key_scale(
                        checkpoint.get_tensor(f"model.language_model.layers.{i}.self_attn.k_proj.bias"), text_key_target
                    )
                    for i in range(LANGUAGE_LAYERS["text_model"])
                ]
            )
    target.mkdir(parents=True, exist_ok=True)
    for voice in voices:
        path = target / f"{voice.stem}.safetensors"
        if path.is_file():
            with safe_open(path, framework="pt") as prompt:
                if prompt.metadata() == _voice_metadata(voice, scales):
                    continue
        export_voice(voice, path, text_key_scales=scales)


def export_runtime_assets(model_dir, output_dir, tokenizer_dir=None, *, text_key_target=TEXT_KEY_TARGET):
    source, target = Path(model_dir), Path(output_dir)
    export_voices(source, target, text_key_target=text_key_target)
    with safe_open(source / "model.safetensors", framework="pt") as checkpoint:
        save_file(
            {
                "weight": checkpoint.get_tensor("model.language_model.embed_tokens.weight").half().contiguous(),
                "tts_input_types": checkpoint.get_tensor("model.tts_input_types.weight").half().contiguous(),
            },
            target / "embeddings.safetensors",
        )
        normalization = {
            name: float(checkpoint.get_tensor(f"model.{name}"))
            for name in ("speech_scaling_factor", "speech_bias_factor")
        }
    (target / "latent_normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
    shutil.copy2(source / "config.json", target / "source_config.json")
    processor = json.loads((source / "preprocessor_config.json").read_text())
    tokenizer_source = (
        Path(tokenizer_dir)
        if tokenizer_dir
        else (source if (source / "tokenizer.json").exists() else processor["language_model_pretrained_name"])
    )
    local_only = isinstance(tokenizer_source, Path) or Path(tokenizer_source).exists()
    AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=local_only).save_pretrained(target / "tokenizer")
