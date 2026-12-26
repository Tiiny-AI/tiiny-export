"""Tests for Muse Glimmer opt-in dynamic 4K W8 vision and on-NPU ArgMax extensions."""

import pytest

from tiiny_export.exporters.common.craft import QuantPrecision
from tiiny_export.exporters.llm.muse_glimmer.specs import (
    MODELS,
    parse_vision_patch_capacity,
)

MODEL = "muse_glimmer_1_5_30b"


def _tiny_text_config():
    from tiiny_export.exporters.llm.muse_glimmer.craft.model import TextConfig

    return TextConfig(
        hidden_size=256,
        intermediate_size=512,
        vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=("sliding_attention", "full_attention"),
        sliding_window=128,
        max_position_embeddings=512,
        theta=10000.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-5,
        qk_scale_factor=1.0,
        output_multiplier=1.0,
        final_logit_softcapping=30.0,
    )


def test_build_decoder_argmax_only_toggle():
    tir = pytest.importorskip("tiiny_ir")
    pytest.importorskip("tiiny_craft")
    from tiiny_export.exporters.llm.muse_glimmer.craft.graph import build_decoder

    cfg = _tiny_text_config()
    prec = QuantPrecision(attention_weights=4, ffn_weights=4, head_weights=4, cache_hmfp=True)

    prog_logits, _ = build_decoder(cfg, seq=1, context=256, precision=prec, argmax_only=False)
    plan_logits = tir.capture_program(prog_logits)
    assert "logits" in prog_logits.dataflow.result_names
    assert "next_token" not in prog_logits.dataflow.result_names
    assert plan_logits.lowered.output_types == ("tensor<1x1x512xf16>",)

    prog_argmax, _ = build_decoder(cfg, seq=1, context=256, precision=prec, argmax_only=True)
    plan_argmax = tir.capture_program(prog_argmax)
    assert "next_token" in prog_argmax.dataflow.result_names
    assert "logits" not in prog_argmax.dataflow.result_names
    assert plan_argmax.lowered.output_types == ("tensor<1x1xsi32>",)


def test_build_verify_s8_argmax_only():
    tir = pytest.importorskip("tiiny_ir")
    pytest.importorskip("tiiny_craft")
    from tiiny_export.exporters.llm.muse_glimmer.craft.graph import build_verify

    cfg = _tiny_text_config()
    prec = QuantPrecision(attention_weights=4, ffn_weights=4, head_weights=4, cache_hmfp=True)

    prog_argmax, _ = build_verify(cfg, width=8, context=256, precision=prec, rolling=False, argmax_only=True)
    plan_argmax = tir.capture_program(prog_argmax)
    names = list(prog_argmax.dataflow.result_names)
    assert "next_tokens" in names
    assert "logits" not in names
    assert plan_argmax.lowered.output_types[names.index("next_tokens")] == "tensor<1x8xsi32>"


def test_dynamic_vision_4k_w8_builder():
    pytest.importorskip("tiiny_craft")
    torch = pytest.importorskip("torch")
    from tiiny_export.exporters.llm.muse_glimmer.craft.vision_dynamic import (
        MuseDynamicVisionConfig,
        build_muse_dynamic_vision_encoder,
        build_muse_vision_inputs,
    )

    vcfg = MuseDynamicVisionConfig(depth=2)
    inputs, valid_tokens = build_muse_vision_inputs(
        torch.zeros(512, 1176),
        torch.tensor([[1, 16, 32]], dtype=torch.long),
        patch_capacity=4096,
    )
    assert tuple(inputs["pixel_values"].shape) == (4096, 1176)
    assert valid_tokens == 128
    graph = build_muse_dynamic_vision_encoder(vcfg, patch_capacity=4096, window=256, bits=8)
    assert graph is not None


def test_vision_patch_capacity_specs_and_groups(tmp_path):
    from tiiny_export.exporters.llm.muse_glimmer.exporter import create_exporter

    assert parse_vision_patch_capacity(None) is None
    assert parse_vision_patch_capacity(4096) == 4096
    with pytest.raises(ValueError, match="multiple of 256"):
        parse_vision_patch_capacity(3000)

    exp_default = create_exporter(
        MODEL, project_root=str(tmp_path), work_dir="work", output_dir="out", model_dir=str(tmp_path)
    )
    vis_d, _ = exp_default._build_craft_groups()
    assert vis_d.params == {"image_size": 448, "expected_num_layers": 50}
    specs_d = {s.name: [b.key for b in s.buckets] for s in exp_default._build_component_specs()}
    assert specs_d["vision_encoder"] == [448]

    exp_4k = create_exporter(
        MODEL,
        project_root=str(tmp_path),
        work_dir="work",
        output_dir="out",
        model_dir=str(tmp_path),
        vision_patch_capacity=4096,
    )
    vis_4k, _ = exp_4k._build_craft_groups()
    assert vis_4k.params == {"image_size": 448, "expected_num_layers": 50, "patch_capacity": 4096}
    specs_4k = {s.name: [b.key for b in s.buckets] for s in exp_4k._build_component_specs()}
    assert specs_4k["vision_encoder"] == [4096]
    assert MODELS[MODEL].vision_patch_capacity is None
