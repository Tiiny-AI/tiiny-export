"""Unit and Tier-1 Craft session tests for Qwen3.5 + MTP export."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tiiny_export.exporters import registry
from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.build import craft_build_groups


def _write_qwen35_config(root: Path, *, mtp_layers: int = 1, num_layers: int = 32) -> None:
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "vision_start_token_id": 248053,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "hidden_act": "silu",
            "layer_types": layer_types,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": mtp_layers,
            "mtp_use_dedicated_embeddings": False,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 4096,
            "deepstack_visual_indexes": [],
        },
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")


def _record_craft_artifact(reg: ArtifactRegistry, root: Path, comp: str, key, stem: str, group_dir: str) -> None:
    hmm = root / group_dir / f"{stem}.hmm"
    port = root / group_dir / f"{stem}.ports.json"
    idx = root / group_dir / "weights.bin.json"
    dat = root / group_dir / "weights.bin"
    hmm.parent.mkdir(parents=True, exist_ok=True)
    hmm.write_text("", encoding="utf-8")
    port.write_text(json.dumps({"graph_inputs": {}}), encoding="utf-8")
    idx.write_text(json.dumps({"format_version": 1, "binary_file": "weights.bin"}), encoding="utf-8")
    dat.write_text("", encoding="utf-8")
    hmms = reg.get_hmm_map(comp)
    ports = {k: reg.get_craft_port(comp, k) for k in hmms}
    hmms[key] = str(hmm)
    ports[key] = str(port)
    reg.record_craft_component(comp, hmms=hmms, ports=ports, assets={}, index=str(idx), data=str(dat), request={})


def test_qwen35_mtp_specs_groups_and_config_builder(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(registry, "check_transformers_lib_version", lambda **kw: True)
    model_dir = tmp_path / "Qwen3.5-9B"
    out_dir = tmp_path / "pkg"
    model_dir.mkdir()
    out_dir.mkdir()
    _write_qwen35_config(model_dir)

    exp = registry.create_exporter(
        "qwen3_5_9b_mtp",
        project_root=str(tmp_path),
        work_dir="work",
        output_dir="out",
        model_dir=str(model_dir),
    )
    specs = {spec.name: spec for spec in exp._build_component_specs()}
    assert set(specs) == {"vision_encoder", "llm", "mtp", "gdn_commit"}
    assert [b.key for b in specs["llm"].buckets] == [256, 5, 1]
    assert [b.key for b in specs["mtp"].buckets] == [256, 4, 1]
    assert [b.key for b in specs["gdn_commit"].buckets] == [5]

    groups = craft_build_groups(exp)
    assert set(groups) == {"vision_encoder", "llm"}
    assert groups["llm"].components == ("llm", "mtp", "gdn_commit")
    assert groups["llm"].params["mtp_num_draft_tokens"] == 4
    assert groups["llm"].params["mtp_sequence_lengths"] == (256, 4, 1)

    reg = ArtifactRegistry()
    _record_craft_artifact(reg, out_dir, "vision_encoder", "dynamic", "vision", "vision_encoder")
    for length in (256, 5, 1):
        _record_craft_artifact(reg, out_dir, "llm", length, f"llm_s{length}", "llm")
    for length in (256, 4, 1):
        _record_craft_artifact(reg, out_dir, "mtp", length, f"mtp_s{length}", "llm")
    _record_craft_artifact(reg, out_dir, "gdn_commit", 5, "gdn_commit_s5", "llm")
    exp.hmm_target_dir = str(out_dir)
    cfg = exp._build_config(reg)

    assert cfg["prefill_path"] == "llm/llm_s256.hmm"
    assert cfg["verify_path"] == "llm/llm_s5.hmm"
    assert cfg["decode_path"] == "llm/llm_s1.hmm"
    assert cfg["verify_ports_path"] == "llm/llm_s5.ports.json"
    assert cfg["input_sequence_lengths"] == (256, 5, 1)
    assert cfg["weight_manifests"]["llm"] == "llm/weights.bin.json"
    assert cfg["weight_manifests"]["mtp"] == "llm/weights.bin.json"
    assert cfg["mtp"] == {
        "num_draft_tokens": 4,
        "verify_length": 5,
        "prefill_path": "llm/mtp_s256.hmm",
        "prefill_ports_path": "llm/mtp_s256.ports.json",
        "catchup_path": "llm/mtp_s4.hmm",
        "catchup_ports_path": "llm/mtp_s4.ports.json",
        "decode_path": "llm/mtp_s1.hmm",
        "decode_ports_path": "llm/mtp_s1.ports.json",
        "commit_path": "llm/gdn_commit_s5.hmm",
        "commit_ports_path": "llm/gdn_commit_s5.ports.json",
    }

    # Legacy qwen3_5_9b must remain completely untouched.
    legacy = registry.create_exporter(
        "qwen3_5_9b",
        project_root=str(tmp_path),
        work_dir="work",
        output_dir="out",
        model_dir=str(model_dir),
    )
    legacy_specs = {spec.name: spec for spec in legacy._build_component_specs()}
    assert set(legacy_specs) == {"vision_encoder", "llm"}
    assert [b.key for b in legacy_specs["llm"].buckets] == [256, 1]
    assert "mtp_num_draft_tokens" not in craft_build_groups(legacy)["llm"].params


def test_qwen35_mtp_missing_weights_rejected(tmp_path: Path) -> None:
    pytest.importorskip("tiiny_ir")
    from tiiny_export.exporters.llm.qwen3_5.craft.model import Qwen35CraftConfig

    _write_qwen35_config(tmp_path, mtp_layers=1)
    # Simulate an AWQ/pruned checkpoint whose config.json declares mtp_num_hidden_layers=1
    # while safetensors contains zero mtp.* weights.
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head.weight": "model-00001.safetensors"}}),
        encoding="utf-8",
    )
    cfg = Qwen35CraftConfig.from_model_dir(tmp_path)
    with pytest.raises(ValueError, match="missing 15 required MTP weight"):
        cfg.validate(
            context_length=65536,
            sequence_lengths=(256, 5, 1),
            mtp_num_draft_tokens=4,
            mtp_sequence_lengths=(256, 4, 1),
            model_dir=tmp_path,
        )


def test_qwen35_precision_supports_mtp_quant_group() -> None:
    pytest.importorskip("tiiny_ir")
    from tiiny_export.core.quantization import parse_quant_groups
    from tiiny_export.exporters.llm.qwen3_5.craft.graph import Qwen35Precision

    default = Qwen35Precision.from_quant(int8=False, quant_groups=None)
    assert default.attention_weights == 4
    assert default.ffn_weights == 4
    assert default.mtp_attention_weights == 4
    assert default.mtp_ffn_weights == 4
    assert "mtp_weights" not in default.to_manifest()

    override = Qwen35Precision.from_quant(int8=False, quant_groups=parse_quant_groups("attention=8,mtp=8"))
    assert override.attention_weights == 8
    assert override.ffn_weights == 4
    assert override.mtp_attention_weights == 8
    assert override.mtp_ffn_weights == 8
    assert override.to_manifest()["mtp_weights"] == 8


def _rms_norm_1p(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + w.float())).to(x.dtype)


def _apply_partial_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rd: int) -> torch.Tensor:
    x_rot, x_pass = x[..., :rd], x[..., rd:]
    half = rd // 2
    rot = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    y_rot = x_rot * cos + rot * sin
    return torch.cat((y_rot, x_pass), dim=-1)


def _make_tiny_config():
    from tiiny_export.exporters.llm.qwen3_5.craft.model import Qwen35CraftConfig

    return Qwen35CraftConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        vocab_size=128,
        max_position_embeddings=256,
        rope_theta=10000.0,
        rotary_dim=64,
        mrope_section=(11, 11, 10),
        tie_word_embeddings=False,
        hidden_act="silu",
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        mtp_use_dedicated_embeddings=False,
    )


def _build_synthetic_weights(cfg) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    h, inter, v = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    nk, nv, dk, dv = (
        cfg.linear_num_key_heads,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    )
    conv_dim = 2 * nk * dk + nv * dv

    def w(*shape: int, scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.float16)

    weights: dict[str, torch.Tensor] = {
        "model.language_model.norm.weight": w(h, scale=0.1),
        "lm_head.weight": w(v, h),
        "mtp.pre_fc_norm_embedding.weight": w(h, scale=0.1),
        "mtp.pre_fc_norm_hidden.weight": w(h, scale=0.1),
        "mtp.fc.weight": w(h, 2 * h),
        "mtp.norm.weight": w(h, scale=0.1),
    }

    def add_full(prefix: str) -> None:
        weights[f"{prefix}.input_layernorm.weight"] = w(h, scale=0.1)
        weights[f"{prefix}.self_attn.q_proj.weight"] = w(nh * hd * 2, h)
        weights[f"{prefix}.self_attn.k_proj.weight"] = w(nkv * hd, h)
        weights[f"{prefix}.self_attn.v_proj.weight"] = w(nkv * hd, h)
        weights[f"{prefix}.self_attn.o_proj.weight"] = w(h, nh * hd)
        weights[f"{prefix}.self_attn.q_norm.weight"] = w(hd, scale=0.1)
        weights[f"{prefix}.self_attn.k_norm.weight"] = w(hd, scale=0.1)
        weights[f"{prefix}.post_attention_layernorm.weight"] = w(h, scale=0.1)
        weights[f"{prefix}.mlp.gate_proj.weight"] = w(inter, h)
        weights[f"{prefix}.mlp.up_proj.weight"] = w(inter, h)
        weights[f"{prefix}.mlp.down_proj.weight"] = w(h, inter)

    for idx, kind in enumerate(cfg.layer_types):
        p = f"model.language_model.layers.{idx}"
        if kind == "linear_attention":
            weights[f"{p}.input_layernorm.weight"] = w(h, scale=0.1)
            weights[f"{p}.linear_attn.in_proj_qkv.weight"] = w(conv_dim, h)
            weights[f"{p}.linear_attn.in_proj_z.weight"] = w(nv * dv, h)
            weights[f"{p}.linear_attn.in_proj_b.weight"] = w(nv, h)
            weights[f"{p}.linear_attn.in_proj_a.weight"] = w(nv, h)
            weights[f"{p}.linear_attn.out_proj.weight"] = w(h, nv * dv)
            weights[f"{p}.linear_attn.conv1d.weight"] = w(conv_dim, 1, 4, scale=0.1)
            weights[f"{p}.linear_attn.norm.weight"] = (1.0 + w(dv, scale=0.05)).to(torch.float16)
            weights[f"{p}.linear_attn.A_log"] = (torch.randn((nv,), generator=g) * 0.2 - 1.0).to(torch.float16)
            weights[f"{p}.linear_attn.dt_bias"] = (torch.randn((nv,), generator=g) * 0.1).to(torch.float16)
            weights[f"{p}.post_attention_layernorm.weight"] = w(h, scale=0.1)
            weights[f"{p}.mlp.gate_proj.weight"] = w(inter, h)
            weights[f"{p}.mlp.up_proj.weight"] = w(inter, h)
            weights[f"{p}.mlp.down_proj.weight"] = w(h, inter)
        else:
            add_full(p)
    add_full("mtp.layers.0")
    return weights


def _make_weight_store(registry_obj, raw_weights: dict[str, torch.Tensor]):
    import tiiny_craft as craft
    from tiiny_craft.weights.registry import DerivedConstant

    class _MemoryReader:
        def __init__(self) -> None:
            self.constants = {
                entry.name: entry for entry in registry_obj.catalog() if isinstance(entry, DerivedConstant)
            }

        def read_checkpoint(self, name: str) -> np.ndarray:
            return raw_weights[name].float().numpy()

        def __call__(self, name: str) -> np.ndarray:
            if name in self.constants:
                return np.asarray(self.constants[name].build())
            return self.read_checkpoint(name)

    reader = _MemoryReader()
    store = craft.WeightStore(reader)
    store.constants = reader.constants
    return store


def _named_results(program, raw_result) -> dict[str, torch.Tensor]:
    names = tuple(program.dataflow.result_names)
    values = raw_result if isinstance(raw_result, tuple) else (raw_result,)
    return dict(zip(names, values, strict=True))


def test_tier1_verify_linear_matches_decode_and_mtp_matches_pytorch() -> None:
    pytest.importorskip("tiiny_craft")
    import tiiny_ir as tir

    import tiiny_craft as craft
    from tiiny_export.exporters.llm.qwen3_5.craft.graph import (
        Qwen35GDNCommitGraph,
        Qwen35Graph,
        Qwen35MTPGraph,
        Qwen35Precision,
    )
    from tiiny_export.exporters.llm.qwen3_5.craft.model import CachePorts, GDNCachePorts
    from tiiny_export.exporters.llm.qwen3_5.craft.weights import RopeTable

    cfg = _make_tiny_config()
    prec = Qwen35Precision(attention_weights=4, ffn_weights=4, head_weights=4, cache_hmfp=False)
    raw = _build_synthetic_weights(cfg)

    # 1. Verify (s=5) vs sequential Decode (s=1) parity in craft.Session on 4-layer model (3 GDN + 1 Full).
    decode_build = Qwen35Graph(cfg, 1, 64, prec, return_hidden=True).build()
    verify_build = Qwen35Graph(cfg, 5, 64, prec, return_hidden=True).build()

    decode_session = craft.Session(_make_weight_store(decode_build.registry, raw), dtype=torch.float32)
    verify_session = craft.Session(_make_weight_store(verify_build.registry, raw), dtype=torch.float32)

    g = torch.Generator().manual_seed(7)
    seq_hidden = (torch.randn(1, 5, cfg.hidden_size, generator=g) * 0.2).to(torch.float32)
    valid_tokens = 3  # test partial-valid verify (3 real tokens + 2 masked pad tokens)
    conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + (
        cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )

    # Run 3 sequential decode steps (stage 0=entry, 1=rope, 2..4=linear 0..2, 5=full 3, 6=head)
    dec_conv = {i: torch.zeros(1, conv_dim, 4, dtype=torch.float32) for i in (0, 1, 2)}
    dec_state = {
        i: torch.zeros(
            1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, dtype=torch.float32
        )
        for i in (0, 1, 2)
    }
    dec_k = torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32)
    dec_v = torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32)
    dec_logits_list = []
    dec_hidden_list = []
    dec_conv_snaps = []
    dec_state_snaps = []
    for t in range(valid_tokens):
        pos = torch.tensor([t], dtype=torch.int32)
        stage_inputs = {
            2: tir.StageInputs(layer_inputs=(GDNCachePorts(dec_conv[0], dec_state[0]),)),
            3: tir.StageInputs(layer_inputs=(GDNCachePorts(dec_conv[1], dec_state[1]),)),
            4: tir.StageInputs(layer_inputs=(GDNCachePorts(dec_conv[2], dec_state[2]),)),
            5: tir.StageInputs(layer_inputs=(CachePorts(dec_k, dec_v),)),
        }
        out = _named_results(
            decode_build.program,
            decode_session.run(
                decode_build.program,
                seq_hidden[:, t : t + 1],
                data_inputs=(
                    pos,
                    pos,
                    pos,
                    torch.tensor([t], dtype=torch.int32),
                    torch.tensor([1], dtype=torch.int32),
                    torch.ones(1, 1, dtype=torch.float32),
                ),
                stage_inputs=stage_inputs,
            ),
        )
        dec_logits_list.append(out["logits"])
        dec_hidden_list.append(out["hidden_states"])
        for i in (0, 1, 2):
            dec_conv[i] = out[f"conv_{i}"].clone()
            dec_state[i] = out[f"state_{i}"].clone()
        dec_conv_snaps.append({i: dec_conv[i].clone() for i in (0, 1, 2)})
        dec_state_snaps.append({i: dec_state[i].clone() for i in (0, 1, 2)})

    # Run single Verify(s=5) call with valid_tokens=3
    v_hidden = seq_hidden.clone()
    v_hidden[:, valid_tokens:] = 0
    v_pos = torch.tensor([0, 1, 2, 0, 0], dtype=torch.int32)
    v_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    v_stage_inputs = {
        2: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
        3: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
        4: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
        5: tir.StageInputs(
            layer_inputs=(
                CachePorts(
                    torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32),
                    torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32),
                ),
            )
        ),
    }
    v_out = _named_results(
        verify_build.program,
        verify_session.run(
            verify_build.program,
            v_hidden,
            data_inputs=(
                v_pos,
                v_pos,
                v_pos,
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([valid_tokens], dtype=torch.int32),
                v_mask,
            ),
            stage_inputs=v_stage_inputs,
        ),
    )

    assert set(v_out) == {"logits", "hidden_states", "gdn_conv", "gdn_kw", "gdn_da"}
    commit_build = Qwen35GDNCommitGraph(cfg, 5).build()
    commit_session = craft.Session(_make_weight_store(commit_build.registry, {}), dtype=torch.float32)
    # Stages in Qwen35GDNCommitGraph: 0=entry, 1..3=unpack(conv,kw,da), 4..6=commit layers 0..2
    commit_stage_inputs = {
        4: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
        5: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
        6: tir.StageInputs(
            layer_inputs=(
                GDNCachePorts(
                    torch.zeros(1, conv_dim, 4, dtype=torch.float32),
                    torch.zeros(
                        1,
                        cfg.linear_num_value_heads,
                        cfg.linear_key_head_dim,
                        cfg.linear_value_head_dim,
                        dtype=torch.float32,
                    ),
                ),
            )
        ),
    }

    for t in range(valid_tokens):
        torch.testing.assert_close(v_out["hidden_states"][:, t : t + 1], dec_hidden_list[t], atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(v_out["logits"][:, t : t + 1], dec_logits_list[t], atol=2e-3, rtol=2e-3)
        step_onehot = torch.zeros(1, 1, 5, 1, dtype=torch.float32)
        step_onehot[0, 0, t, 0] = 1.0
        c_out = _named_results(
            commit_build.program,
            commit_session.run(
                commit_build.program,
                step_onehot,
                data_inputs=(v_out["gdn_conv"], v_out["gdn_kw"], v_out["gdn_da"]),
                stage_inputs=commit_stage_inputs,
            ),
        )
        for i in (0, 1, 2):
            torch.testing.assert_close(c_out[f"conv_{i}"], dec_conv_snaps[t][i], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(c_out[f"state_{i}"], dec_state_snaps[t][i], atol=2e-3, rtol=2e-3)

    # 2. MTP graph (s=1) vs exact PyTorch Qwen3.5 MTP reference math.
    mtp_build = Qwen35MTPGraph(cfg, 1, 64, prec, include_lm_head=True).build()
    mtp_session = craft.Session(_make_weight_store(mtp_build.registry, raw), dtype=torch.float32)

    emb = (torch.randn(1, 1, cfg.hidden_size, generator=g) * 0.2).to(torch.float32)
    tgt_h = (torch.randn(1, 1, cfg.hidden_size, generator=g) * 0.2).to(torch.float32)
    pos0 = torch.tensor([0], dtype=torch.int32)
    mtp_stage_inputs = {
        3: tir.StageInputs(
            layer_inputs=(
                CachePorts(
                    torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32),
                    torch.zeros(1, cfg.num_key_value_heads, 64, cfg.head_dim, dtype=torch.float32),
                ),
            )
        )
    }
    mtp_out = _named_results(
        mtp_build.program,
        mtp_session.run(
            mtp_build.program,
            emb,
            data_inputs=(
                tgt_h,
                pos0,
                pos0,
                pos0,
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            ),
            stage_inputs=mtp_stage_inputs,
        ),
    )

    # Pure PyTorch Qwen3.5 MTP reference (embedding FIRST, hidden SECOND, all norms 1+w)
    e_norm = _rms_norm_1p(emb, raw["mtp.pre_fc_norm_embedding.weight"])
    h_norm = _rms_norm_1p(tgt_h, raw["mtp.pre_fc_norm_hidden.weight"])
    x = F.linear(torch.cat((e_norm, h_norm), dim=-1), raw["mtp.fc.weight"].float())
    res = x
    xn = _rms_norm_1p(x, raw["mtp.layers.0.input_layernorm.weight"])
    qg = F.linear(xn, raw["mtp.layers.0.self_attn.q_proj.weight"].float()).view(
        1, 1, cfg.num_attention_heads, 2 * cfg.head_dim
    )
    q = _rms_norm_1p(qg[..., : cfg.head_dim], raw["mtp.layers.0.self_attn.q_norm.weight"]).transpose(1, 2)
    gate = qg[..., cfg.head_dim :]
    k = _rms_norm_1p(
        F.linear(xn, raw["mtp.layers.0.self_attn.k_proj.weight"].float()).view(
            1, 1, cfg.num_key_value_heads, cfg.head_dim
        ),
        raw["mtp.layers.0.self_attn.k_norm.weight"],
    ).transpose(1, 2)
    v = (
        F.linear(xn, raw["mtp.layers.0.self_attn.v_proj.weight"].float())
        .view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
        .transpose(1, 2)
    )
    cos = torch.from_numpy(RopeTable(cfg, 64, "cos").build()[0:1]).float().view(1, 1, 1, cfg.rotary_dim)
    sin = torch.from_numpy(RopeTable(cfg, 64, "sin").build()[0:1]).float().view(1, 1, 1, cfg.rotary_dim)
    q = _apply_partial_rope_ref(q, cos, sin, cfg.rotary_dim)
    k = _apply_partial_rope_ref(k, cos, sin, cfg.rotary_dim)
    k_rep = k.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, dim=1)
    v_rep = v.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, dim=1)
    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(cfg.head_dim)
    attn = F.softmax(scores, dim=-1)
    ctx = torch.matmul(attn, v_rep).transpose(1, 2) * torch.sigmoid(gate.float())
    ctx_flat = ctx.reshape(1, 1, cfg.num_attention_heads * cfg.head_dim)
    x = res + F.linear(ctx_flat, raw["mtp.layers.0.self_attn.o_proj.weight"].float())
    res = x
    xn = _rms_norm_1p(x, raw["mtp.layers.0.post_attention_layernorm.weight"])
    mlp = F.linear(
        F.silu(F.linear(xn, raw["mtp.layers.0.mlp.gate_proj.weight"].float()))
        * F.linear(xn, raw["mtp.layers.0.mlp.up_proj.weight"].float()),
        raw["mtp.layers.0.mlp.down_proj.weight"].float(),
    )
    x = res + mlp
    ref_hidden = _rms_norm_1p(x, raw["mtp.norm.weight"])
    ref_logits = F.linear(ref_hidden, raw["lm_head.weight"].float())

    cos_h = F.cosine_similarity(mtp_out["mtp_hidden_states"].reshape(-1), ref_hidden.reshape(-1), dim=0)
    cos_l = F.cosine_similarity(mtp_out["logits"].reshape(-1), ref_logits.reshape(-1), dim=0)
    assert cos_h.item() > 0.9999, f"MTP hidden cosine too low: {cos_h.item()}"
    assert cos_l.item() > 0.9999, f"MTP logits cosine too low: {cos_l.item()}"


_QWEN35_9B_MODEL_DIR = os.environ.get("TIINY_EXPORT_QWEN35_9B_MODEL_DIR", "").strip()


@pytest.mark.skipif(
    not _QWEN35_9B_MODEL_DIR or not (Path(_QWEN35_9B_MODEL_DIR) / "config.json").is_file(),
    reason="set TIINY_EXPORT_QWEN35_9B_MODEL_DIR to a local Qwen3.5-9B checkpoint to run real-weight parity",
)
def test_tier1_real_qwen35_9b_mtp_matches_pytorch() -> None:
    import tiiny_ir as tir
    from safetensors import safe_open

    import tiiny_craft as craft
    from tiiny_export.exporters.llm.qwen3_5.craft.graph import Qwen35MTPGraph, Qwen35Precision
    from tiiny_export.exporters.llm.qwen3_5.craft.model import CachePorts, Qwen35CraftConfig
    from tiiny_export.exporters.llm.qwen3_5.craft.weights import Qwen35WeightResolver, RopeTable

    model_dir = Path(_QWEN35_9B_MODEL_DIR)
    cfg = Qwen35CraftConfig.from_model_dir(model_dir)
    cfg.validate(
        context_length=256,
        sequence_lengths=(256, 5, 1),
        mtp_num_draft_tokens=4,
        mtp_sequence_lengths=(256, 4, 1),
        model_dir=model_dir,
    )
    prec = Qwen35Precision(attention_weights=4, ffn_weights=4, head_weights=4, cache_hmfp=False)
    mtp_build = Qwen35MTPGraph(cfg, 1, 256, prec, include_lm_head=True).build()
    resolver = Qwen35WeightResolver(model_dir, mtp_build.registry)
    session = craft.Session(craft.WeightStore(resolver), dtype=torch.float32)

    g = torch.Generator().manual_seed(123)
    emb = (torch.randn(1, 1, cfg.hidden_size, generator=g) * 0.1).to(torch.float32)
    tgt_h = (torch.randn(1, 1, cfg.hidden_size, generator=g) * 0.1).to(torch.float32)
    pos0 = torch.tensor([0], dtype=torch.int32)
    out = _named_results(
        mtp_build.program,
        session.run(
            mtp_build.program,
            emb,
            data_inputs=(
                tgt_h,
                pos0,
                pos0,
                pos0,
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            ),
            stage_inputs={
                3: tir.StageInputs(
                    layer_inputs=(
                        CachePorts(
                            torch.zeros(1, cfg.num_key_value_heads, 256, cfg.head_dim, dtype=torch.float32),
                            torch.zeros(1, cfg.num_key_value_heads, 256, cfg.head_dim, dtype=torch.float32),
                        ),
                    )
                )
            },
        ),
    )

    weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    def load_bf16(key: str) -> torch.Tensor:
        with safe_open(str(model_dir / weight_map[key]), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key).float()

    e_norm = _rms_norm_1p(emb, load_bf16("mtp.pre_fc_norm_embedding.weight"))
    h_norm = _rms_norm_1p(tgt_h, load_bf16("mtp.pre_fc_norm_hidden.weight"))
    x = F.linear(torch.cat((e_norm, h_norm), dim=-1), load_bf16("mtp.fc.weight"))
    res = x
    xn = _rms_norm_1p(x, load_bf16("mtp.layers.0.input_layernorm.weight"))
    qg = F.linear(xn, load_bf16("mtp.layers.0.self_attn.q_proj.weight")).view(
        1, 1, cfg.num_attention_heads, 2 * cfg.head_dim
    )
    q = _rms_norm_1p(qg[..., : cfg.head_dim], load_bf16("mtp.layers.0.self_attn.q_norm.weight")).transpose(1, 2)
    gate = qg[..., cfg.head_dim :]
    k = _rms_norm_1p(
        F.linear(xn, load_bf16("mtp.layers.0.self_attn.k_proj.weight")).view(
            1, 1, cfg.num_key_value_heads, cfg.head_dim
        ),
        load_bf16("mtp.layers.0.self_attn.k_norm.weight"),
    ).transpose(1, 2)
    v = (
        F.linear(xn, load_bf16("mtp.layers.0.self_attn.v_proj.weight"))
        .view(1, 1, cfg.num_key_value_heads, cfg.head_dim)
        .transpose(1, 2)
    )
    cos = torch.from_numpy(RopeTable(cfg, 256, "cos").build()[0:1]).float().view(1, 1, 1, cfg.rotary_dim)
    sin = torch.from_numpy(RopeTable(cfg, 256, "sin").build()[0:1]).float().view(1, 1, 1, cfg.rotary_dim)
    q = _apply_partial_rope_ref(q, cos, sin, cfg.rotary_dim)
    k = _apply_partial_rope_ref(k, cos, sin, cfg.rotary_dim)
    k_rep = k.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, dim=1)
    v_rep = v.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(cfg.head_dim)
    ctx = torch.matmul(F.softmax(scores, dim=-1), v_rep).transpose(1, 2) * torch.sigmoid(gate)
    x = res + F.linear(
        ctx.reshape(1, 1, cfg.num_attention_heads * cfg.head_dim),
        load_bf16("mtp.layers.0.self_attn.o_proj.weight"),
    )
    res = x
    xn = _rms_norm_1p(x, load_bf16("mtp.layers.0.post_attention_layernorm.weight"))
    mlp = F.linear(
        F.silu(F.linear(xn, load_bf16("mtp.layers.0.mlp.gate_proj.weight")))
        * F.linear(xn, load_bf16("mtp.layers.0.mlp.up_proj.weight")),
        load_bf16("mtp.layers.0.mlp.down_proj.weight"),
    )
    ref_hidden = _rms_norm_1p(res + mlp, load_bf16("mtp.norm.weight"))
    ref_logits = F.linear(ref_hidden, load_bf16("lm_head.weight"))

    cos_h = F.cosine_similarity(out["mtp_hidden_states"].reshape(-1), ref_hidden.reshape(-1), dim=0)
    cos_l = F.cosine_similarity(out["logits"].reshape(-1), ref_logits.reshape(-1), dim=0)
    assert cos_h.item() > 0.9999, f"Real Qwen3.5-9B MTP hidden cosine: {cos_h.item()}"
    assert cos_l.item() > 0.9999, f"Real Qwen3.5-9B MTP logits cosine: {cos_l.item()}"
    assert int(out["logits"].argmax(-1).item()) == int(ref_logits.argmax(-1).item())


def test_seven_graph_binding_registry_merge_shares_lm_head() -> None:
    pytest.importorskip("tiiny_craft")
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.llm.qwen3_5.craft.graph import (
        Qwen35GDNCommitGraph,
        Qwen35Graph,
        Qwen35MTPGraph,
        Qwen35Precision,
    )

    cfg = _make_tiny_config()
    prec = Qwen35Precision(attention_weights=8, ffn_weights=4, head_weights=8, cache_hmfp=True)
    llm_builds = [
        Qwen35Graph(cfg, seq_len, 256, prec, return_hidden=True).build()
        for seq_len in (256, 5, 1)
    ]
    mtp_builds = [
        Qwen35MTPGraph(cfg, seq_len, 256, prec, include_lm_head=(seq_len == 1)).build()
        for seq_len in (256, 4, 1)
    ]
    commit_build = Qwen35GDNCommitGraph(cfg, 5).build()
    merged = BindingRegistry.merge(
        [*(b.registry for b in llm_builds), *(b.registry for b in mtp_builds), commit_build.registry]
    )
    assert merged.parameter_bindings["norm.weight"].source == "model.language_model.norm.weight"
    assert merged.parameter_bindings["mtp_norm.weight"].source == "mtp.norm.weight"
    assert merged.parameter_bindings["lm_head.weight"].source == "lm_head.weight"
    assert "mtp.fc.weight" in merged.parameter_bindings
    assert "mtp.layers.0.self_attn.q_proj.weight" in merged.parameter_bindings
