"""Muse model-specific contracts, with no model download or device dependency."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from tiiny_export.exporters.llm.muse_glimmer.specs import MODELS


MODEL = "muse_glimmer_1_5_30b"


EMBED = "model.language_model.embed_tokens.weight"


def test_profile(tmp_path):
    from tiiny_export.exporters.llm.muse_glimmer.exporter import create_exporter

    exporter = create_exporter(
        MODEL, project_root=str(tmp_path), work_dir="work", output_dir="out", model_dir=str(tmp_path)
    )
    vision, decoder = exporter._build_craft_groups()
    assert vision.params == {"image_size": 448, "expected_num_layers": 50}
    assert decoder.params["input_sequence_lengths"] == (256, 1)
    assert decoder.params["cache_hmfp"] and not decoder.params["int8"]
    assert (MODELS[MODEL].context_length, MODELS[MODEL].llm_layers) == (65536, 52)


def test_image_placeholders():
    from scripts.muse_glimmer.smoke import assemble_embeddings

    table = torch.arange(32).reshape(8, 4).half()
    ids = torch.tensor([[1] + [7] * 256 + [2]])
    projected = torch.randn(1, 256, 4).half()
    embeddings = assemble_embeddings(ids, table, 7, projected)
    assert torch.equal(embeddings[:, 1:-1], projected)
    assert torch.equal(embeddings[:, [0, -1]], table[[1, 2]][None])
    with pytest.raises(ValueError, match="placeholder"):
        assemble_embeddings(ids, table, 7)
    with pytest.raises(ValueError, match="placeholder"):
        assemble_embeddings(ids[:, :20], table, 7, projected)


def test_embedding_conversion(tmp_path):
    pytest.importorskip("tiiny_craft")
    from tiiny_export.exporters.common.craft import token_embedding_asset
    from tiiny_export.exporters.llm.muse_glimmer.craft.weights import write_embedding

    values = torch.randn(2051, 64).bfloat16()
    asset = token_embedding_asset(vocab_size=2051, hidden_size=64, source=EMBED)["token_embedding.safetensors"]
    save_file({EMBED: values}, tmp_path / "model.safetensors")
    write_embedding(tmp_path, asset, tmp_path / "asset.safetensors")
    assert torch.equal(load_file(tmp_path / "asset.safetensors")["weight"], values.half())


def test_vision_rotary_matches_transformers():
    pytest.importorskip("tiiny_craft")
    hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    from tiiny_export.exporters.llm.muse_glimmer.craft.vision import attention_bindings
    from tiiny_export.exporters.llm.muse_glimmer.craft.weights import VisionRotary

    cfg = hf.MuseGlimmerVisionConfig(rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
    grid = torch.tensor([[1, 32, 32]])
    positions = hf.get_vision_position_ids(grid, spatial_merge_size=1, kwargs={}).flip(-1) + 1
    reference = hf.MuseGlimmerVisionRotaryEmbedding(cfg)(torch.empty(1), positions)
    for part, target in zip(("cos", "sin"), reference, strict=True):
        actual = VisionRotary(10000.0, part).build().reshape(-1, 2, 64)
        np.testing.assert_allclose(actual[:, :, :48].reshape(-1, 96), target.numpy(), atol=1e-6)
    bias = np.arange(1536, dtype=np.float32)
    padded = attention_bindings()["attn.q_proj.bias"].resolve("").evaluate(lambda _: bias).reshape(16, 2, 64)
    np.testing.assert_array_equal(padded[:, :, :48].reshape(-1), bias)
    assert not padded[:, :, 48:].any()


def test_decoder_vs_transformers_across_window(tmp_path):
    """Compare a padded prefill and four cached steps with full recomputation."""
    tir = pytest.importorskip("tiiny_ir")
    craft = pytest.importorskip("tiiny_craft")
    hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    from tiiny_export.exporters.common.craft import CachePorts, QuantPrecision
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_export.exporters.llm.muse_glimmer.craft.graph import build_decoder
    from tiiny_export.exporters.llm.muse_glimmer.craft.model import TextConfig

    def t(n):
        return torch.tensor([n], dtype=torch.int32)

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        base = tmp_path
        config = hf.MuseGlimmerTextConfig(
            hidden_size=128,
            intermediate_size=256,
            vocab_size=256,
            num_attention_heads=2,
            head_dim=64,
            num_key_value_heads=1,
            num_hidden_layers=4,
            sliding_window=16,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            attn_implementation="eager",
        )
        model = hf.MuseGlimmerTextModel(config).eval()
        for key, w in model.named_parameters():
            if "layernorm" in key:
                w.uniform_(-0.3, 0.3)
        head = torch.randn(256, 128) * 0.04
        state = {"model.language_model." + k: v for k, v in model.state_dict().items()}
        state["lm_head.weight"] = head
        save_file(state, base / "model.safetensors")
        (base / "config.json").write_text(json.dumps(dict(model_type="muse_glimmer", text_config=config.to_dict())))
        cfg = TextConfig.load(base)
        ids = torch.randint(3, 255, (1, 19))
        caches = [CachePorts(torch.zeros(1, 1, 128, 64), torch.zeros(1, 1, 128, 64)) for i in range(4)]
        for past, seq, curr in [(0, 16, 15), (15, 1, 1), (16, 1, 1), (17, 1, 1), (18, 1, 1)]:
            expected = model(ids[:, : past + curr], use_cache=False).last_hidden_state[:, -1:]
            logits = torch.nn.functional.linear(expected, head)
            target = (
                logits * (cfg.output_multiplier / cfg.final_logit_softcapping)
            ).tanh() * cfg.final_logit_softcapping
            p, reg = build_decoder(cfg, seq, 128, QuantPrecision(4, 4, 4, cache_hmfp=True))
            resolver = CraftWeightResolver(base, reg)
            session = craft.Session(craft.WeightStore(resolver), dtype=torch.float32)
            mask_length = (16 + seq - 1 + 15) // 16 * 16
            r = torch.arange(seq)[:, None] + past
            c = torch.arange(mask_length)[None, :] + max(0, past - 16 + 1)
            mask = torch.where((c <= r) & (c > r - 16), 0.0, -65504.0)[None, None]
            inp = model.embed_tokens.weight[ids[:, past : past + seq]]
            ports = iter(caches)
            stage_inputs = {
                i: tir.StageInputs([next(ports) for _ in range(s.steps)])
                for i, s in enumerate((p, *p.following))
                if s.layer_ports is not None
            }
            actual = session.run(p, inp, stage_inputs=stage_inputs, data_inputs=(t(past), t(curr), mask))
            if isinstance(actual, dict):
                actual = actual["logits"]
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)
            assert actual.argmax() == target.argmax()


def test_package_requires_both_components(tmp_path):
    from tiiny_export.exporters.common.component_spec import ArtifactRegistry
    from tiiny_export.exporters.llm.muse_glimmer.exporter import create_exporter

    model = create_exporter(
        MODEL, project_root=str(tmp_path), work_dir="work", output_dir="out", model_dir=str(tmp_path / "Muse")
    )
    reg = ArtifactRegistry()

    def record(component, buckets):
        reg.record_craft_component(
            component,
            hmms={k: f"{component}/{k}.hmm" for k in buckets},
            ports={k: f"{component}/{k}.ports.json" for k in buckets},
            assets={},
            index=f"{component}/weights.bin.json",
            data=f"{component}/weights.bin",
            request={},
        )

    record("llm", (1, 256))
    with pytest.raises(RuntimeError, match="vision encoder"):
        model._build_config(reg)
    record("vision_encoder", (448,))
    config = model._build_config(reg)
    assert config["prefill_path"] == "llm/256.hmm"
    assert config["decode_ports_path"] == "llm/1.ports.json"
    assert config["vision_path"] == "vision_encoder/448.hmm"
    assert config["vision_ports_path"] == "vision_encoder/448.ports.json"
    assert config["sliding_window"] == 2048
    assert config["weight_manifests"] == {
        "llm": "llm/weights.bin.json",
        "vision_encoder": "vision_encoder/weights.bin.json",
    }


@pytest.mark.parametrize(("bits", "proposal"), [(4, False), (8, False), (4, True)])
def test_output_head_batches_match_standard_quantization(tmp_path, monkeypatch, bits, proposal):
    pytest.importorskip("tiiny_craft")
    pytest.importorskip("tiiny_ir")
    from tiiny_craft import nn
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_export.exporters.llm.muse_glimmer.craft.model import Head, TextConfig
    from tiiny_export.exporters.llm.muse_glimmer.craft.verifier import Shortlist
    from tiiny_export.exporters.llm.muse_glimmer.craft.weights import MuseWeightResolver

    # 2,112 rows exercise a full batch and a short aligned tail.
    cfg = TextConfig(
        hidden_size=128,
        intermediate_size=256,
        vocab_size=2112,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        layer_types=("full_attention",),
        sliding_window=16,
        max_position_embeddings=128,
        theta=500000.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.196,
        final_logit_softcapping=20.0,
    )
    bindings = nn.ModelBindings()
    rows = tuple(sorted(torch.randperm(2112, generator=torch.Generator().manual_seed(5))[:2080].tolist()))
    bindings.bind_model(Shortlist(cfg, rows) if proposal else Head(cfg, bits))
    registry = bindings.finish()
    w = torch.randn(2112, 128, generator=torch.Generator().manual_seed(23)).bfloat16()
    save_file({"lm_head.weight": w}, tmp_path / "model.safetensors")
    stock = CraftWeightResolver(tmp_path, registry)
    muse = MuseWeightResolver(tmp_path, registry)
    assert len(stock.quantized) == 2
    expected = {key: stock(key) for key in stock.quantized}
    monkeypatch.setattr(CraftWeightResolver, "_quantize_payload", lambda *_: pytest.fail("used the FP32 path"))
    for key, value in expected.items():
        np.testing.assert_array_equal(muse(key), value)
