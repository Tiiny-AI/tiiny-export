"""Repackaging from another checkpoint must not keep the previous checkpoint's host assets."""

from __future__ import annotations

import json
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tiiny_export.exporters.tts.vibevoice import assets as base_assets
from tiiny_export.exporters.tts.vibevoice.exporter import VibeVoiceExporter
from tiiny_export.exporters.tts.vibevoice.realtime import assets as realtime_assets
from tiiny_export.exporters.tts.vibevoice.realtime.exporter import VibeVoiceRealtimeExporter
from tiiny_export.exporters.tts.vibevoice.realtime.specs import HIDDEN_SIZE, LANGUAGE_LAYERS


class _Tokenizer:
    def add_special_tokens(self, tokens):
        pass

    def convert_tokens_to_ids(self, token):
        return 1

    def save_pretrained(self, target):
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer.json").write_text("{}")


AUTO_TOKENIZER = SimpleNamespace(from_pretrained=lambda *args, **kwargs: _Tokenizer())
EMBED = "model.language_model.embed_tokens.weight"


def _write_json(path, document):
    path.write_text(json.dumps(document))


def test_vibevoice_repackage_refreshes_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(base_assets, "AutoTokenizer", AUTO_TOKENIZER)
    package = tmp_path / "package"
    head = dict(ddpm_num_steps=1000, ddpm_beta_schedule="cosine", prediction_type="v", ddpm_num_inference_steps=5)
    for value in (1.0, 2.0):
        model = tmp_path / f"model{value}"
        model.mkdir()
        _write_json(model / "config.json", {"diffusion_head_config": head, "decoder_config": {"vocab_size": 8}})
        _write_json(model / "preprocessor_config.json", {"language_model_pretrained_name": "unused"})
        tensors = {
            EMBED: torch.full((2, 2), value),
            "model.speech_scaling_factor": torch.tensor(value),
            "model.speech_bias_factor": torch.tensor(value),
        }
        save_file(tensors, model / "model.safetensors")
        _write_json(model / "model.safetensors.index.json", {"weight_map": dict.fromkeys(tensors, "model.safetensors")})

        exporter = SimpleNamespace(model_dir=str(model), hmm_target_dir=str(package))
        VibeVoiceExporter._copy_model_assets(exporter)

        assert load_file(package / "embeddings.safetensors")["weight"][0, 0].item() == value


@pytest.fixture
def fake_voice_runtime(monkeypatch):
    """Stand in for the SDK packing and the pickled prompt; the voice conversion itself is real."""
    bfp = types.ModuleType("tcim.test_utils.bfp")
    bfp.cast_fp_data_to_act_hmfp_data = lambda value, *args, out_dtype: value.astype(out_dtype)
    for name in ("tcim", "tcim.test_utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, bfp.__name__, bfp)

    def load_prompt(source, **kwargs):
        value = float(source.read_text())
        prompt = {}
        for name, layers in (
            ("lm", LANGUAGE_LAYERS["text_model"]),
            ("tts_lm", LANGUAGE_LAYERS["tts_model"]),
            ("neg_tts_lm", LANGUAGE_LAYERS["tts_model"]),
        ):
            tensors = [torch.full((1, 2, 1, 64), value)] * layers
            cache = SimpleNamespace(key_cache=tensors, value_cache=tensors)
            prompt[name] = {"past_key_values": cache}
        prompt["neg_tts_lm"]["last_hidden_state"] = torch.full((1, 1, HIDDEN_SIZE), value)
        return prompt

    monkeypatch.setattr(realtime_assets.torch, "load", load_prompt)


def test_realtime_repackage_refreshes_embeddings_and_voices(tmp_path, monkeypatch, fake_voice_runtime):
    monkeypatch.setattr(realtime_assets, "AutoTokenizer", AUTO_TOKENIZER)
    package = tmp_path / "package"
    # The second checkpoint's voice prompt is older than the first conversion.
    for value, mtime in ((1.0, None), (2.0, 1_000_000)):
        model = tmp_path / f"model{value}"
        (model / "voices").mkdir(parents=True)
        (model / "voices" / "speaker.pt").write_text(str(value))
        if mtime is not None:
            os.utime(model / "voices" / "speaker.pt", (mtime, mtime))
        _write_json(model / "config.json", {})
        _write_json(model / "preprocessor_config.json", {"language_model_pretrained_name": "unused"})
        save_file(
            {
                EMBED: torch.full((2, 2), value),
                "model.tts_input_types.weight": torch.zeros(2, 2),
                "model.speech_scaling_factor": torch.tensor(value),
                "model.speech_bias_factor": torch.tensor(value),
            },
            model / "model.safetensors",
        )

        exporter = SimpleNamespace(
            model_dir=str(model),
            hmm_target_dir=str(package),
            artifact_registry=SimpleNamespace(get_craft_component=lambda name: None),
        )
        VibeVoiceRealtimeExporter._copy_model_assets(exporter)

        assert load_file(package / "embeddings.safetensors")["weight"][0, 0].item() == value
        assert load_file(package / "voices" / "speaker.safetensors")["negative_hidden"][0, 0, 0].item() == value
