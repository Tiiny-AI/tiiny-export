"""Golden config.json snapshot tests for representative model ConfigBuilders (R5 lock)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from tiiny_export.exporters import registry
from tiiny_export.exporters.common.component_spec import ArtifactRegistry


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_configs.json"

ACTIVE_1D = {"shape": [1], "dtype": "int32", "packing": None}
KV_FP16_1024 = {"shape": [1, 8, 1024, 128], "dtype": "float16", "packing": None}
KV_HMFP8_K = {"shape": [1, 8, 24576, 128], "dtype": "int8", "packing": {"axis": 3}}
KV_HMFP8_V = {"shape": [1, 8, 24576, 128], "dtype": "int8", "packing": {"axis": 2}}


def _record_craft(
    reg: ArtifactRegistry,
    root: Path,
    comp: str,
    key,
    stem: str,
    graph_inputs: dict,
    *,
    group_dir: str | None = None,
    weight_options: dict | None = None,
) -> None:
    gd = group_dir or comp
    hmm = root / gd / f"{stem}.hmm"
    port = root / gd / f"{stem}.ports.json"
    idx = root / gd / "weights.bin.json"
    dat = root / gd / "weights.bin"
    hmm.parent.mkdir(parents=True, exist_ok=True)
    hmm.write_text("", encoding="utf-8")
    port.write_text(json.dumps({"graph_inputs": graph_inputs}), encoding="utf-8")
    idx.write_text(json.dumps({"format_version": 1, "binary_file": "weights.bin"}), encoding="utf-8")
    dat.write_text("", encoding="utf-8")

    hmms = reg.get_hmm_map(comp)
    ports = {k: reg.get_craft_port(comp, k) for k in hmms}
    hmms[key] = str(hmm)
    ports[key] = str(port)
    req = {"weight_options": weight_options} if weight_options is not None else {}
    reg.record_craft_component(
        comp,
        hmms=hmms,
        ports=ports,
        assets={},
        index=str(idx),
        data=str(dat),
        request=req,
    )


def _populate_from_specs(
    exporter,
    reg: ArtifactRegistry,
    root: Path,
    *,
    dynamic_ports_by_comp: dict[str, dict] | None = None,
    shared_group_components: dict[str, str] | None = None,
) -> None:
    dynamic_ports_by_comp = dynamic_ports_by_comp or {}
    shared_group_components = shared_group_components or {}
    for spec in exporter._build_component_specs():
        if not spec.enabled or spec.kind == "runtime":
            continue
        if spec.kind == "cpu_onnx":
            onnx_file = root / f"{spec.name}.onnx"
            onnx_file.write_text("", encoding="utf-8")
            reg.record_onnx(spec.name, "__default__", str(onnx_file))
            continue
        keys = [b.key for b in spec.buckets] or ["__default__"]
        for key in keys:
            stem = f"{spec.name}_{str(key).replace(':', 'x')}"
            _record_craft(
                reg,
                root,
                spec.name,
                key,
                stem,
                dynamic_ports_by_comp.get(spec.name, {}),
                group_dir=shared_group_components.get(spec.name),
            )


def build_golden_configs(tmp_path: Path, monkeypatch) -> dict[str, dict]:
    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    results: dict[str, dict] = {}

    # 1. flux.3_image_klein
    d = tmp_path / "flux3_klein"
    d.mkdir()
    reg = ArtifactRegistry()
    exp = registry.create_exporter(
        "flux.3_image_klein", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d)
    )
    _populate_from_specs(
        exp,
        reg,
        d,
        dynamic_ports_by_comp={
            "text_encoder": {"active_tokens": ACTIVE_1D, "key_cache": KV_FP16_1024, "value_cache": KV_FP16_1024},
            "transformer_image_stream": {"active_tokens": ACTIVE_1D},
            "transformer_reference_stream": {"active_tokens": ACTIVE_1D},
            "transformer_text_stream": {"active_tokens": ACTIVE_1D},
            "transformer_joint": {"active_tokens": ACTIVE_1D},
            "transformer_output": {"active_tokens": ACTIVE_1D},
        },
        shared_group_components={
            "transformer_image_stream": "transformer",
            "transformer_reference_stream": "transformer",
            "transformer_text_stream": "transformer",
            "transformer_joint": "transformer",
            "transformer_output": "transformer",
        },
    )
    exp.hmm_target_dir = str(d)
    results["flux.3_image_klein"] = exp._build_config(reg)

    # 2. qwen_image_2.1
    d = tmp_path / "qwen_image_2.1"
    d.mkdir()
    reg = ArtifactRegistry()
    exp = registry.create_exporter(
        "qwen_image_2.1", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d)
    )
    _populate_from_specs(
        exp,
        reg,
        d,
        dynamic_ports_by_comp={"transformer_target_image": {"active_tokens": ACTIVE_1D}},
        shared_group_components={
            "transformer_prefix_text": "transformer",
            "transformer_prefix_image": "transformer",
            "transformer_target_image": "transformer",
        },
    )
    exp.hmm_target_dir = str(d)
    results["qwen_image_2.1"] = exp._build_config(reg)

    # 3. minimax_h3_image
    d = tmp_path / "minimax_h3_image"
    d.mkdir()
    (d / "vae_config.json").write_text(json.dumps({"latents_mean": [0.0] * 24, "latents_std": [1.0] * 24}))
    (d / "pdd_config.json").write_text(
        json.dumps({"num_inference_steps": 6, "sigmas": [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]})
    )
    reg = ArtifactRegistry()
    exp = registry.create_exporter(
        "minimax_h3_image", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d)
    )
    _populate_from_specs(
        exp,
        reg,
        d,
        dynamic_ports_by_comp={
            "vision_encoder": {"active_patches": ACTIVE_1D},
            "text_encoder": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part2": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part3": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part4": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "denoiser": {"active_tokens": ACTIVE_1D},
            "denoiser_part2": {"active_tokens": ACTIVE_1D},
            "denoiser_part3": {"active_tokens": ACTIVE_1D},
            "denoiser_part4": {"active_tokens": ACTIVE_1D},
            "denoiser_part5": {"active_tokens": ACTIVE_1D},
        },
    )
    exp.hmm_target_dir = str(d)
    results["minimax_h3_image"] = exp._build_config(reg)

    # 4. Remaining image_gen representatives
    image_gen_dynamic = {
        "flux.2_klein_4b": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "krea2_turbo": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "anima": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "ernie_image_turbo": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "stable_diffusion_3_5_large": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "z_image_turbo": ({"transformer": {"active_tokens": ACTIVE_1D}}, {}),
        "moss_image_base": (
            {"transformer": {"active_tokens": ACTIVE_1D}, "transformer_uncond": {"active_tokens": ACTIVE_1D}},
            {"transformer": "transformer", "transformer_uncond": "transformer"},
        ),
        "hidream_o1_image_dev": (
            {
                "denoiser": {"active_image_tokens": ACTIVE_1D},
                "reference_denoiser": {"active_image_tokens": ACTIVE_1D},
            },
            {"text_prefill": "denoiser", "reference_text_prefill": "denoiser", "reference_denoiser": "denoiser"},
        ),
        "sensenova_u1_8b_mot_infographic": (
            {"denoiser": {"active_tokens": ACTIVE_1D}},
            {
                "text_prefill": "unified_model",
                "text_decode": "unified_model",
                "image_condition_prefill": "unified_model",
                "denoiser": "unified_model",
            },
        ),
    }
    for mt, (dyn_ports, shared) in image_gen_dynamic.items():
        d = tmp_path / mt.replace(".", "_")
        d.mkdir()
        reg = ArtifactRegistry()
        exp = registry.create_exporter(mt, project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d))
        _populate_from_specs(exp, reg, d, dynamic_ports_by_comp=dyn_ports, shared_group_components=shared)
        exp.hmm_target_dir = str(d)
        results[mt] = exp._build_config(reg)

    # 5. nemotron3_nano_4b
    d = tmp_path / "nemotron3_nano_4b"
    m = tmp_path / "nemotron_model"
    d.mkdir()
    m.mkdir()
    (m / "config.json").write_text(
        json.dumps({"model_type": "nemotron_h", "num_hidden_layers": 42, "max_position_embeddings": 131072})
    )
    (d / "token_embedding.safetensors").write_text("", encoding="utf-8")
    reg = ArtifactRegistry()
    exp = registry.create_exporter(
        "nemotron3_nano_4b", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(m)
    )
    _populate_from_specs(exp, reg, d)
    exp.hmm_target_dir = str(d)
    results["nemotron3_nano_4b"] = exp._build_config(reg)

    # 6. qwen3_vl_4b
    d = tmp_path / "qwen3_vl_4b"
    d.mkdir()
    save_file({"weight": torch.zeros(10, 2560, dtype=torch.float16)}, str(d / "token_embedding.safetensors"))
    reg = ArtifactRegistry()
    exp = registry.create_exporter("qwen3_vl_4b", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d))
    _populate_from_specs(exp, reg, d, dynamic_ports_by_comp={"vision_encoder": {"active_patches": ACTIVE_1D}})
    exp.hmm_target_dir = str(d)
    exp._get_current_time = lambda: "2026-01-01T00:00:00"
    results["qwen3_vl_4b"] = exp._build_config(reg)

    return results


def test_config_builders_match_golden_snapshots(tmp_path: Path, monkeypatch) -> None:
    expected = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    actual = build_golden_configs(tmp_path, monkeypatch)
    assert set(actual) == set(expected)
    for model_type, expected_cfg in expected.items():
        assert actual[model_type] == expected_cfg, f"{model_type} config.json output drifted!"


def test_minimax_h3_package_only_recovers_recorded_precision(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    d = tmp_path / "h3_pkg"
    d.mkdir()
    (d / "vae_config.json").write_text(json.dumps({"latents_mean": [0.0] * 24, "latents_std": [1.0] * 24}))
    (d / "pdd_config.json").write_text(
        json.dumps({"num_inference_steps": 6, "sigmas": [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0]})
    )
    reg = ArtifactRegistry()
    exp = registry.create_exporter(
        "minimax_h3_image", project_root=str(d), work_dir="w", output_dir="o", model_dir=str(d), int8=False
    )
    _populate_from_specs(
        exp,
        reg,
        d,
        dynamic_ports_by_comp={
            "vision_encoder": {"active_patches": ACTIVE_1D},
            "text_encoder": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part2": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part3": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "text_encoder_part4": {"key_cache": KV_HMFP8_K, "value_cache": KV_HMFP8_V},
            "denoiser": {"active_tokens": ACTIVE_1D},
            "denoiser_part2": {"active_tokens": ACTIVE_1D},
            "denoiser_part3": {"active_tokens": ACTIVE_1D},
            "denoiser_part4": {"active_tokens": ACTIVE_1D},
            "denoiser_part5": {"active_tokens": ACTIVE_1D},
        },
    )
    # Simulate an artifacts.json recorded with int8 denoiser/vae even though package-only runs with int8=False
    for comp, key, bits in (
        ("denoiser", "denoiser", 8),
        ("vae_decode", "vae_decode", 8),
        ("vision_encoder", "vision_encoder", 8),
    ):
        existing_hmms = reg.get_hmm_map(comp)
        existing_ports = {k: reg.get_craft_port(comp, k) for k in existing_hmms}
        pkg = reg.get_weight_packages()[comp]
        reg.record_craft_component(
            comp,
            hmms=existing_hmms,
            ports=existing_ports,
            assets={},
            index=pkg["index"],
            data=pkg["data"],
            request={"weight_options": {key: {"bits": bits, "sensitive_bits": 8}}},
        )
    exp.hmm_target_dir = str(d)
    cfg = exp._build_config(reg)
    assert cfg["precision"]["denoiser"] == 8
    assert cfg["precision"]["vae"] == 8
    assert cfg["precision"]["vision_encoder"] == 8


def test_firered_shared_text_paths(tmp_path: Path) -> None:
    from tiiny_export.exporters.ocr.firered_ocr.config_builder import FireRedOCRConfigBuilder
    from tiiny_export.exporters.ocr.firered_ocr.specs import MODELS

    cfg = MODELS["firered_ocr"]
    reg = ArtifactRegistry()
    for length in cfg.input_sequence_lengths:
        _record_craft(reg, tmp_path, "llm", length, f"text_{length}", {})
    for size in cfg.image_sizes:
        _record_craft(reg, tmp_path, "vision_encoder", size, "vision", {})
    save_file({"weight": torch.ones(2, 4)}, tmp_path / cfg.embeddings["token_embedding.safetensors"])
    config = FireRedOCRConfigBuilder(
        model_name="firered_ocr", cfg=cfg, output_dir=str(tmp_path), create_time="test"
    ).build(artifact_registry=reg)
    for mode, length in (("prefill", 256), ("decode", 1)):
        assert config[f"{mode}_path"] == f"llm/text_{length}.hmm"
        assert config[f"{mode}_ports_path"] == f"llm/text_{length}.ports.json"
        assert all(bucket[f"hmm_{mode}_path"] == config[f"{mode}_path"] for bucket in config["models"])
