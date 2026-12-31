"""Drama 3 backbone, block-FP8 experts, Codebook-MTP and streaming codec with synthetic checkpoints."""

import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F


tir = pytest.importorskip("tiiny_ir")
craft = pytest.importorskip("tiiny_craft")
drama = import_module("tiiny_export.exporters.tts.fish_drama3.craft.weights")


# Backbone graph and configuration


def _backbone_config(*, tiny=False):
    layers = 4 if tiny else 40
    return {
        "model_type": "fish_omni",
        "audio_decoder_config": {"decoder_type": "codebook_mtp_shared"},
        "quantization_config": {"quant_method": "bsgemm-moe", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "fish_omni_text",
            "hidden_size": 256 if tiny else 2048,
            "num_hidden_layers": layers,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4),
            "mlp_layer_types": ["moe"] * layers,
            "num_experts": 32 if tiny else 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 128 if tiny else 512,
            "shared_expert_intermediate_size": 128 if tiny else 512,
            "num_attention_heads": 4 if tiny else 16,
            "num_key_value_heads": 2,
            "head_dim": 128 if tiny else 256,
            "linear_num_key_heads": 2 if tiny else 16,
            "linear_num_value_heads": 16 if tiny else 32,
            "linear_key_head_dim": 64 if tiny else 128,
            "linear_value_head_dim": 64 if tiny else 128,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "vocab_size": 128 if tiny else 252288,
            "max_position_embeddings": 512 if tiny else 262144,
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": 0.5 if tiny else 0.25,
                "rope_theta": 1e7,
            },
        },
    }


def _backbone_pipeline(root, config):
    from tiiny_export.exporters.tts.fish_drama3.craft.export import Drama3Pipeline

    (root / "config.json").write_text(json.dumps(config))
    return Drama3Pipeline(model_dir=root, model_name="drama3", context_length=10240, expected_num_layers=40)


def test_drama3_full_backbone_without_weights(tmp_path):
    from tiiny_craft.weights.registry import BindingRegistry

    pipeline = _backbone_pipeline(tmp_path, _backbone_config())

    prefill, decode = pipeline.build_graphs()
    assert (prefill.bucket, decode.bucket) == (256, 1)
    assert prefill.weight_group == decode.weight_group == "llm"
    assert prefill.registry.operand_bindings == decode.registry.operand_bindings
    registry = BindingRegistry.merge((prefill.registry, decode.registry))
    resolver = pipeline.create_resolver("llm", registry, tmp_path / "cache")
    assert pipeline.lookup_assets()["token_embedding.safetensors"].shape == (252288, 2048)

    for i in range(40):
        ports = prefill.program.following[i + 1].layer_ports  # The first stage is RoPE.
        assert ports == decode.program.following[i + 1].layer_ports
        if i % 4 == 3:
            assert ports.key.shape == ports.value.shape == (1, 2, 10240, 256)
            assert (ports.key.role, ports.value.role) == ("k", "v")
        else:
            assert ports.conv.shape == (1, 8192, 4)
            assert ports.state.shape == (1, 32, 128, 128)

        experts = f"model.language_model.layers.{i}.mlp.experts"
        for proj in ("gate", "up", "down"):
            rows, cols = (2048, 512) if proj == "down" else (512, 2048)
            group, _ = resolver.quantized[f"{experts}.{proj}.mantissa"]
            assert group.kind == "experts" and group.bits == 4
            assert group.source.shape == (256, rows, cols)
            sources = tuple(f"{experts}.{j}.{proj}_proj.weight" for j in range(256))
            assert group.source.checkpoint_binding.sources == sources
            assert group.mantissa.shape == (256, cols // 64, 64, rows)
            assert group.scale.shape == (256, cols // 64, 1, rows)

    linear = [i for i in range(40) if i % 4 != 3]
    for graph in (prefill, decode):
        length = graph.bucket
        flow = graph.program.dataflow
        assert flow.arguments[0].spec.shape == (1, length, 2048)
        outputs = dict(zip(flow.result_names, tir.lower_program(graph.program).output_types, strict=True))
        expected = {"logits": "tensor<1x1x252288xf16>", "hidden_states": f"tensor<1x{length}x2048xf16>"}
        expected.update({f"conv_{i}": "tensor<1x8192x4xf16>" for i in linear})
        if length == 1:  # Prefill updates recurrent states in place.
            expected.update({f"state_{i}": "tensor<1x32x128x128xf16>" for i in linear})
        assert outputs == expected
    assert not resolver.reads


@pytest.mark.parametrize(
    "section,key,value,message",
    [
        ("audio_decoder_config", "decoder_type", "fast_ar", "Codebook-MTP"),
        ("quantization_config", "weight_block_size", [64, 128], "128x128"),
        ("text_config", "moe_intermediate_size", 448, "FP8 block size"),
        ("text_config", "tie_word_embeddings", True, "separate lm_head"),
        ("text_config", "rotary_interleaved", True, "non-interleaved"),
    ],
)
def test_reject_incompatible_checkpoint(tmp_path, section, key, value, message):
    config = _backbone_config()
    config[section][key] = value
    with pytest.raises(ValueError, match=message):
        _ = _backbone_pipeline(tmp_path, config).config


def test_drama3_text_config_defaults(tmp_path):
    config = _backbone_config()
    del config["text_config"]["rope_parameters"]["partial_rotary_factor"]
    parsed = _backbone_pipeline(tmp_path, config).config
    assert parsed.rotary_dim == 64
    assert parsed.norm_topk_prob is True
    config["text_config"]["norm_topk_prob"] = False
    assert _backbone_pipeline(tmp_path, config).config.norm_topk_prob is False


@pytest.mark.parametrize(
    "int8,overrides",
    [(False, None), (True, None), (False, "attention=8,ffn=4,moe=8"), (True, "mlp=4,moe=4")],
)
def test_precision_matches_qwen35(int8, overrides):
    from tiiny_export.core.quantization import parse_quant_groups
    from tiiny_export.exporters.llm.qwen3_5_moe.craft.graph import Qwen35MoePrecision
    from tiiny_export.exporters.tts.fish_drama3.craft.graph import Drama3Precision

    groups = parse_quant_groups(overrides) if overrides else None
    actual = Drama3Precision.from_quant(int8=int8, quant_groups=groups)
    expected = Qwen35MoePrecision.from_quant(int8=int8, quant_groups=groups)
    assert actual.to_manifest() == expected.to_manifest()


# Block-FP8 expert weights


def _save_shards(root, weights, scales):
    index = {}
    for shard, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
        save_file(tensors, root / shard)
        index.update(dict.fromkeys(tensors, shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def _fp8_expert(shape, rng, *, offset, divisor):
    rows, cols = shape
    fp8 = (torch.randn(shape, generator=rng) * 32).to(torch.float8_e4m3fn)
    scale = (torch.rand(rows // 128, cols // 128, generator=rng) + offset) / divisor
    # Expand both block axes independently of the exporter's dequantizer.
    return fp8, scale, fp8.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)


_PREFIX = "model.language_model.layers.3.mlp"
_EXPERTS = f"{_PREFIX}.experts"
_HIDDEN, _WIDTH, _COUNT = 384, 256, 4


def _build_mlp(bits: int, *, separate: bool):
    from tiiny_export.exporters.llm.qwen3_5_moe.craft.model import Qwen35MoeSparseMLP
    from tiiny_export.exporters.tts.fish_drama3.craft.model import Drama3SparseMLP

    config = SimpleNamespace(
        hidden_size=_HIDDEN,
        intermediate_size=_WIDTH,
        moe_intermediate_size=_WIDTH,
        num_experts=_COUNT,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    cls = Drama3SparseMLP if separate else Qwen35MoeSparseMLP
    mlp = cls(config, bits=bits, shared_bits=8)
    bindings = craft.nn.ModelBindings()
    stage = bindings.bind_model(mlp, prefix=_PREFIX)
    graph = tir.GraphBuilder({"hidden": tir.TensorSpec((1, 1, _HIDDEN))})
    program = graph.build({"out": graph.call(stage, graph.inputs[0], outputs=1)})
    return program, bindings.finish()


def _expert_checkpoint(root: Path):
    rng = torch.Generator().manual_seed(1337)
    weights, scales, reference = {}, {}, {}
    for proj in ("gate", "up", "down"):
        rows, cols = (_HIDDEN, _WIDTH) if proj == "down" else (_WIDTH, _HIDDEN)
        for i in range(_COUNT):
            key = f"{_EXPERTS}.{i}.{proj}_proj.weight"
            weights[key], scales[key + "_scale_inv"], reference[key] = _fp8_expert(
                (rows, cols), rng, offset=0.1, divisor=512
            )
        weights[f"{_PREFIX}.shared_expert.{proj}_proj.weight"] = (
            torch.randn(rows, cols, generator=rng) * 0.04
        ).bfloat16()
    weights[f"{_PREFIX}.gate.weight"] = torch.randn(_COUNT, _HIDDEN, generator=rng).bfloat16()
    weights[f"{_PREFIX}.shared_expert_gate.weight"] = torch.randn(1, _HIDDEN, generator=rng).bfloat16()
    _save_shards(root, weights, scales)
    return weights, scales, reference


@pytest.mark.parametrize("bits", [4, 8])
def test_drama3_matches_qwen35_moe(tmp_path, bits):
    from tiiny_export.exporters.llm.qwen3_5_moe.craft.weights import Qwen35MoeWeightResolver

    weights, scales, reference = _expert_checkpoint(tmp_path)
    program, registry = _build_mlp(bits, separate=True)
    resolver = drama.Drama3WeightResolver(tmp_path, registry)
    assert not resolver.reads

    # Materialize only a miniature baseline in Qwen3.5's original, fused checkpoint layout.
    fused = {key: value for key, value in weights.items() if key not in reference}
    for name, projections in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
        fused[f"{_EXPERTS}.{name}"] = torch.stack(
            [
                torch.cat([reference[f"{_EXPERTS}.{i}.{proj}_proj.weight"] for proj in projections])
                for i in range(_COUNT)
            ]
        )
    baseline = tmp_path / "qwen"
    baseline.mkdir()
    save_file(fused, baseline / "model.safetensors")
    original, qwen_registry = _build_mlp(bits, separate=False)
    qwen = Qwen35MoeWeightResolver(baseline, qwen_registry)

    for proj in ("gate", "up", "down"):
        key = f"{_EXPERTS}.{proj}"
        for field in ("mantissa", "scale"):
            np.testing.assert_array_equal(resolver(f"{key}.{field}"), qwen(f"{key}.{field}"))
    assert resolver.reads == dict.fromkeys(reference.keys() | scales.keys(), 1)
    for key, expected in reference.items():
        np.testing.assert_array_equal(resolver.read_checkpoint(key), expected.numpy())
    assert resolver.source_tensor_meta(next(iter(reference))) is None
    for proj in ("gate", "up", "down"):
        key = f"{_EXPERTS}.{proj}.weight"
        np.testing.assert_array_equal(resolver.read_logical(key), qwen.read_logical(key))

    inputs = torch.randn(1, 1, _HIDDEN, generator=torch.Generator().manual_seed(42))
    actual = craft.Session(craft.WeightStore(resolver), dtype=torch.float32).run(program, inputs)
    expected = craft.Session(craft.WeightStore(qwen), dtype=torch.float32).run(original, inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_scale_only_change_invalidates_quantized_cache(tmp_path):
    _, scales, _ = _expert_checkpoint(tmp_path)
    _, registry = _build_mlp(4, separate=True)
    key = f"{_EXPERTS}.gate.scale"
    scale_key = f"{_EXPERTS}.0.gate_proj.weight_scale_inv"

    def resolve():
        return drama.Drama3WeightResolver(tmp_path, registry, cache_dir=tmp_path / "cache")

    first = resolve()(key)
    hit = resolve()
    np.testing.assert_array_equal(hit(key), first)
    assert not hit.reads
    scales[scale_key] *= 2
    save_file(scales, tmp_path / "scales.safetensors")
    second = resolve()(key)
    np.testing.assert_array_equal(second[0], first[0] * 2)
    np.testing.assert_array_equal(second[1:], first[1:])


def test_missing_expert_scale_fails(tmp_path):
    _, scales, _ = _expert_checkpoint(tmp_path)
    key = f"{_EXPERTS}.2.down_proj.weight_scale_inv"
    del scales[key]
    save_file(scales, tmp_path / "scales.safetensors")
    _, registry = _build_mlp(8, separate=True)
    with pytest.raises(KeyError, match="2.down_proj.weight_scale_inv"):
        drama.Drama3WeightResolver(tmp_path, registry)(f"{_EXPERTS}.down.mantissa")


@pytest.mark.parametrize("rows,cols", [(512, 2048), (2048, 512)])
def test_drama3_full_projection_shape(rows, cols):
    rng = torch.Generator().manual_seed(5)
    weight = (torch.randn(rows, cols, generator=rng) * 40).to(torch.float8_e4m3fn)
    scale_inv = torch.rand(rows // 128, cols // 128, generator=rng)
    expected = weight.float() * scale_inv.repeat_interleave(128, 0).repeat_interleave(128, 1)
    torch.testing.assert_close(drama.dequantize_fp8_blocks(weight, scale_inv), expected, rtol=0, atol=0)


def test_invalid_fp8_format():
    weight = torch.zeros(128, 256, dtype=torch.float8_e4m3fn)
    scale_inv = torch.ones(1, 2)
    with pytest.raises(TypeError, match="E4M3FN"):
        drama.dequantize_fp8_blocks(weight.half(), scale_inv)
    with pytest.raises(TypeError, match="FP32"):
        drama.dequantize_fp8_blocks(weight, scale_inv.half())
    with pytest.raises(ValueError, match="divisible"):
        drama.dequantize_fp8_blocks(weight[:, :192], scale_inv)
    with pytest.raises(ValueError, match="weight_scale_inv shape"):
        drama.dequantize_fp8_blocks(weight, scale_inv.T)
    with pytest.raises(ValueError, match="finite"):
        drama.dequantize_fp8_blocks(weight, scale_inv.fill_(float("nan")))


# Prefill and decode against Qwen3.5 MoE


@torch.no_grad()
def _backbone_checkpoint(root: Path):
    """Write a miniature Fish checkpoint and keep the same weights in Qwen's fused layout."""
    hf = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    config = _backbone_config(tiny=True)
    text = config["text_config"]
    text["tie_word_embeddings"] = False
    (root / "config.json").write_text(json.dumps(config))
    hf_text = {k: v for k, v in text.items() if k not in ("model_type", "mlp_layer_types")}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = hf.Qwen3_5MoeForCausalLM(hf.Qwen3_5MoeTextConfig(**hf_text)).eval()
    rng = torch.Generator().manual_seed(17)
    weights, scales = {}, {}
    for name, parameter in reference.named_parameters():
        key = name.replace("model.", "model.language_model.", 1)
        if ".experts." not in key:
            if key.endswith("conv1d.weight"):
                parameter.normal_(std=0.1, generator=rng)
            elif key.endswith("A_log"):
                parameter.normal_(mean=-1.0, std=0.2, generator=rng)
            elif key.endswith("norm.weight"):
                parameter.add_(torch.randn(parameter.shape, generator=rng) * 0.05)
            weights[key] = parameter.bfloat16()
            parameter.copy_(weights[key])
            continue

        prefix, projection = key.rsplit(".", 1)
        names = ("gate", "up") if projection == "gate_up_proj" else ("down",)
        for i, expert in enumerate(parameter):
            for proj, matrix in zip(names, expert.chunk(len(names), dim=0), strict=True):
                source = f"{prefix}.{i}.{proj}_proj.weight"
                weights[source], scales[source + "_scale_inv"], restored = _fp8_expert(
                    matrix.shape, rng, offset=0.5, divisor=1536
                )
                matrix.copy_(restored)
    _save_shards(root, weights, scales)
    return reference


@pytest.mark.parametrize("inputs,prefill_counts", [("tokens", (67,)), ("hidden", (67,)), ("tokens", (256, 11))])
@torch.no_grad()
def test_prefill_then_decode_matches_qwen35(tmp_path, inputs, prefill_counts):
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.tts.fish_drama3.craft.graph import Drama3Graph, Drama3Precision
    from tiiny_export.exporters.tts.fish_drama3.craft.model import CachePorts, Drama3Config, GDNCachePorts

    reference = _backbone_checkpoint(tmp_path)
    cfg = Drama3Config.from_model_dir(tmp_path)
    cfg.validate(context_length=512, sequence_lengths=(256, 1))
    precision = Drama3Precision.from_quant(int8=False, quant_groups=None, cache_hmfp=False)
    prefill = Drama3Graph(cfg, 256, 512, precision)
    prompt = prefill.build()
    step = Drama3Graph(cfg, 1, 512, precision).build()
    merged = BindingRegistry.merge((prompt.registry, step.registry))
    resolver = drama.Drama3WeightResolver(tmp_path, merged)
    session = craft.Session(craft.WeightStore(resolver, cache_bytes=128 << 20), dtype=torch.float32)

    # Each prefill scan covers four 64-token chunks. Exercise both a boundary and masked trailing chunks.
    prefix, steps = sum(prefill_counts), 3
    padded_length = 256 * len(prefill_counts)
    rng = torch.Generator().manual_seed(8)
    if inputs == "tokens":
        hidden = reference.model.embed_tokens(torch.randint(cfg.vocab_size, (1, padded_length), generator=rng))
    else:
        hidden = torch.randn(1, padded_length, cfg.hidden_size, generator=rng) * 0.2
    expected = reference.model(inputs_embeds=hidden[:, : prefix + steps], use_cache=True)
    logits = reference.lm_head(expected.last_hidden_state)
    linear = prefill.linear_cache_specs()
    caches = [
        GDNCachePorts(torch.zeros(linear.conv.shape), torch.zeros(linear.state.shape)) for _ in prefill.linear_indices
    ]
    kv = CachePorts(torch.zeros(prefill.full_cache_spec().shape), torch.zeros(prefill.full_cache_spec().shape))

    past = 0
    for count in (*prefill_counts, *([1] * steps)):
        is_prefill = count > 1
        program = prompt.program if is_prefill else step.program
        x = hidden[:, past : past + (256 if is_prefill else 1)]
        offset = torch.arange(x.shape[1], dtype=torch.int32)
        positions = (offset + past).masked_fill(offset >= count, 0)
        valid = torch.tensor([past], dtype=torch.int32)
        current = torch.tensor([count], dtype=torch.int32)
        result = session.run(
            program,
            x,
            data_inputs=(positions, valid, current, (offset < count).float()[None]),
            stage_inputs={i + 2: tir.StageInputs(layer_inputs=(cache,)) for i, cache in enumerate([*caches, kv])},
        )
        out = dict(zip(program.dataflow.result_names, result, strict=True))
        stop = past + count
        assert out["hidden_states"].shape == x.shape
        got, target = out["hidden_states"][:, :count], expected.last_hidden_state[:, past:stop]
        torch.testing.assert_close(got, target, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(out["logits"], logits[:, stop - 1 : stop], rtol=2e-3, atol=2e-3)
        assert out["logits"].argmax(-1).item() == logits[:, stop - 1].argmax(-1).item()
        # Prefill updates recurrent state in place. Decode returns the replacement state.
        for i, cache in enumerate(caches):
            state = cache.state if is_prefill else out[f"state_{i}"]
            caches[i] = GDNCachePorts(out[f"conv_{i}"], state)
        past = stop

    for i, cache in enumerate(caches):
        torch.testing.assert_close(cache.conv, expected.cache.get_conv_state(i), atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(cache.state, expected.cache.get_recurrent_state(i), atol=2e-3, rtol=2e-3)
    full = expected.cache.layers[-1]
    torch.testing.assert_close(kv.key[:, :, :stop], full.keys, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(kv.value[:, :, :stop], full.values, atol=2e-3, rtol=2e-3)


# Codebook-MTP


def _mtp_pipeline(root, *, cache_hmfp=True, **audio_overrides):
    from tiiny_export.exporters.tts.fish_drama3.craft.export import CodebookMTPPipeline

    config = {
        "model_type": "fish_omni",
        "text_config": {"hidden_size": 128, "vocab_size": 256, "max_position_embeddings": 512},
        "semantic_start_token_id": 128,
        "semantic_end_token_id": 255,
        "eos_token_id": 1,
        "audio_decoder_config": {
            "decoder_type": "codebook_mtp_shared",
            "dim": 128,
            "n_head": 2,
            "n_local_heads": 1,
            "head_dim": 128,
            "rotary_percent": 0.5,
            "rotary_interleaved": True,
            "rope_base": 1e7,
            "attention_qk_norm": False,
            "norm_eps": 1e-6,
            "intermediate_size": 256,
            "shared_enrichment_layers": 4,
            "n_layer": 4,
            "num_codebooks": 10,
            "vocab_size": 128,
            "vq_feature_placement": "backbone_partial",
            "vq_backbone_codebooks": 1,
            "max_seq_len": 11,
        },
    }
    config["audio_decoder_config"].update(audio_overrides)
    (root / "config.json").write_text(json.dumps(config))
    return CodebookMTPPipeline(model_dir=root, model_name="drama3", context_length=256, cache_hmfp=cache_hmfp)


@pytest.mark.parametrize(
    "key,value", [("n_layer", 3), ("rotary_interleaved", False), ("vq_backbone_codebooks", 2), ("use_moe", True)]
)
def test_incompatible_tower(tmp_path, key, value):
    with pytest.raises(ValueError):
        _ = _mtp_pipeline(tmp_path, **{key: value}).config


def test_mtp_graph_contract(tmp_path):
    pipeline = _mtp_pipeline(tmp_path)
    graphs = pipeline.build_graphs()
    assert len(graphs) == 18
    assert {graph.weight_group for graph in graphs} == {"mtp"}
    assert {graph.name for graph in graphs} == {
        entry.name for entry in type(pipeline)(**pipeline.worker_kwargs()).graph_entries()
    }
    for index, (prefill, decode) in enumerate(zip(graphs[::2], graphs[1::2], strict=True)):
        assert prefill.component == decode.component == f"mtp_{index + 1}"
        assert (prefill.bucket, decode.bucket) == (256, 1)
        assert prefill.program.dataflow.result_names == ("hidden_states",)
        assert decode.program.dataflow.result_names == ("hidden_states", "logits")
        # RoPE has no cache. The final vocabulary projection is decode-only.
        a = [stage.layer_ports for stage in prefill.program.following[1:]]
        b = [stage.layer_ports for stage in decode.program.following[1:-1]]
        assert a == b and len(a) == (5 if index == 0 else 1)
        for pair in a:
            assert pair.key.shape == pair.value.shape == (1, 1, 256, 128)
            assert (pair.key.role, pair.value.role) == ("k", "v")
    assert pipeline.lookup_assets()["codebook_embeddings.safetensors"].shape == (1280, 128)


def _mtp_checkpoint(rng):
    weights = {"audio_decoder.codebook_embeddings.weight": torch.randn(1280, 128, generator=rng)}
    for shared, count in [(True, 4), (False, 9)]:
        for i in range(count):
            if shared:
                prefix = f"audio_decoder_mtp_shared.layers.{i}."
                embed = "semantic_embedding"
            else:
                prefix = f"audio_decoder_mtp.layers.{i}."
                embed = "codebook_embedding"
                weights[f"audio_decoder_mtp.heads.{i}.weight"] = torch.randn(128, 128, generator=rng) * 0.06
            for name, shape in {
                embed: (128, 128),
                "enorm": (128,),
                "hnorm": (128,),
                "eh_proj": (128, 256),
                "final_layernorm": (128,),
                "transformer_layer.attention_norm": (128,),
                "transformer_layer.attention.q_norm": (128,),
                "transformer_layer.attention.k_norm": (128,),
                "transformer_layer.attention.wqkv": (768, 128),
                "transformer_layer.attention.wo": (128, 256),
                "transformer_layer.ffn_norm": (128,),
                "transformer_layer.feed_forward.w1": (256, 128),
                "transformer_layer.feed_forward.w3": (256, 128),
                "transformer_layer.feed_forward.w2": (128, 256),
            }.items():
                weights[prefix + name + ".weight"] = torch.randn(shape, generator=rng) * 0.06
    return weights


def _mtp_reference_layer(weights, prefix, hidden, ids, semantic, unseen):
    # Uncached PyTorch reference in original Fish row order, without the Craft RoPE permutation.
    def w(name):
        return weights[prefix + name + ".weight"]

    def norm(x, name):
        return F.rms_norm(x, (128,), 1 + w(name), 1e-6)

    def rotate(t):
        phase = torch.outer(torch.arange(len(t)), 1e7 ** (-torch.arange(0, 64, 2).float() / 64))
        pairs = torch.view_as_complex(t[..., :64].reshape(len(t), -1, 32, 2))
        rotated = torch.view_as_real(pairs * torch.polar(torch.ones_like(phase), phase)[:, None]).flatten(-2)
        return torch.cat((rotated, t[..., 64:]), -1).transpose(0, 1)

    table = "semantic_embedding" if "shared" in prefix else "codebook_embedding"
    embed = w(table)[ids] * semantic[:, None] + unseen
    x = F.linear(torch.cat((norm(embed, "enorm"), norm(hidden, "hnorm")), -1), w("eh_proj"))
    q, gate, k, v = F.linear(norm(x, "transformer_layer.attention_norm"), w("transformer_layer.attention.wqkv")).split(
        (256, 256, 128, 128), -1
    )
    q = rotate(norm(q.reshape(-1, 2, 128), "transformer_layer.attention.q_norm"))
    k = rotate(norm(k[:, None], "transformer_layer.attention.k_norm"))
    y = F.scaled_dot_product_attention(q, k.expand_as(q), v[None].expand_as(q), is_causal=True)
    x = x + F.linear(y.transpose(0, 1).reshape(-1, 256) * gate.sigmoid(), w("transformer_layer.attention.wo"))
    u = norm(x, "transformer_layer.ffn_norm")
    ff = F.silu(F.linear(u, w("transformer_layer.feed_forward.w1"))) * F.linear(
        u, w("transformer_layer.feed_forward.w3")
    )
    return norm(x + F.linear(ff, w("transformer_layer.feed_forward.w2")), "final_layernorm")


@torch.no_grad()
def test_cached_mtp_matches_teacher_forcing(tmp_path):
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.tts.fish_drama3.craft.model import CachePorts

    pipeline = _mtp_pipeline(tmp_path, cache_hmfp=False)
    rng = torch.Generator().manual_seed(17)
    weights = _mtp_checkpoint(rng)
    save_file(weights, tmp_path / "model.safetensors")
    graphs = pipeline.build_graphs()
    registry = BindingRegistry.merge(tuple(g.registry for g in graphs))
    sources = {key for binding in registry.parameter_bindings.values() for key in binding.sources}
    sources.update(asset.source for asset in pipeline.lookup_assets().values())
    assert sources == set(weights) and len(sources) == 192
    resolver = pipeline.create_resolver("mtp", registry, tmp_path / "cache")
    session = craft.Session(craft.WeightStore(resolver), dtype=torch.float32)

    # Pair current frame p with the label at p+1, including text -> audio and audio -> text.
    frames = torch.randint(128, (6, 10), generator=rng)
    audio = torch.tensor([False, True, False, True, True, True])
    ids = frames[1:]
    semantic = audio[1:].float()
    unseen = weights["audio_decoder.codebook_embeddings.weight"][frames[:-1, 2:] + 128 * torch.arange(2, 10)]
    unseen = unseen.sum(1) * audio[:-1, None]
    initial = torch.randn(5, 128, generator=rng)
    ref = initial
    for i in range(4):
        ref = _mtp_reference_layer(
            weights, f"audio_decoder_mtp_shared.layers.{i}.", ref, ids[:, 0], semantic, unseen if i == 0 else 0
        )
    expected = []
    for i in range(9):
        ref = _mtp_reference_layer(weights, f"audio_decoder_mtp.layers.{i}.", ref, ids[:, i], semantic, 0)
        expected.append(ref)

    shape = (1, 1, 256, 128)
    caches = [CachePorts(torch.zeros(shape), torch.zeros(shape)) for _ in range(13)]
    for past, count in [(0, 3), (3, 1), (4, 1)]:
        length = 256 if past == 0 else 1
        rows = slice(past, past + count)

        def pad(t):
            result = t.new_zeros((1, length, *t.shape[1:]))
            result[0, :count] = t[rows]
            return result

        hidden = pad(initial)
        for i, spec in enumerate(graphs[int(past > 0) :: 2]):
            inputs = [
                pad(ids[:, i].int()),
                pad(semantic[:, None]),
                pad(torch.arange(5, dtype=torch.int32))[0],
                torch.tensor([past], dtype=torch.int32),
                torch.tensor([count], dtype=torch.int32),
            ]
            if i == 0:
                inputs.append(pad(unseen))
            layer_caches = caches[:5] if i == 0 else [caches[4 + i]]
            outputs = session.run(
                spec.program,
                hidden,
                data_inputs=tuple(inputs),
                stage_inputs={j + 2: tir.StageInputs(layer_inputs=(pair,)) for j, pair in enumerate(layer_caches)},
            )
            hidden = outputs[0] if past else outputs
            torch.testing.assert_close(hidden[0, :count], expected[i][rows], atol=1e-4, rtol=1e-4)
            if past:
                logits = F.linear(expected[i][rows], weights[f"audio_decoder_mtp.heads.{i}.weight"])
                torch.testing.assert_close(outputs[1][0], logits, atol=1e-4, rtol=1e-4)


# Streaming codec: DAC encoder, RVQ and DAC decoder.


def test_codec_graph_contract(tmp_path):
    from tiiny_craft.weights.registry import BindingRegistry
    from tiiny_export.exporters.tts.fish_drama3.craft.export import Drama3CodecPipeline

    pipe = Drama3CodecPipeline(model_dir=tmp_path, model_name="drama3")
    encoder, decoder = pipe.build_graphs()
    assert (encoder.bucket, decoder.bucket) == (64, 8)
    assert encoder.weight_group == decoder.weight_group == "codec"
    assert encoder.inputs["pcm"].shape == (1, 1, 131072)
    assert encoder.inputs["dac_attention_mask"].shape == (1, 1, 256, 768)
    assert encoder.inputs["attention_mask"].shape == (1, 1, 64, 192)
    assert encoder.outputs["codes"] == tir.TensorSpec((1, 10, 64), "int32")
    assert decoder.inputs["codes"] == tir.TensorSpec((1, 10, 8), "int32")
    assert decoder.inputs["attention_mask"].shape == (1, 1, 8, 144)
    assert decoder.outputs["pcm"].shape == (1, 1, 16384)
    for i, history in enumerate((6, 18, 54, 6), start=14):
        assert decoder.inputs[f"dac_state_{i}"].shape == (1, 96, history)
    for spec, lengths in ((encoder, [768] * 4 + [192] * 8), (decoder, [144] * 8)):
        flow = spec.program.dataflow
        assert tuple(port.name for port in flow.arguments) == tuple(spec.inputs)
        assert flow.result_names == tuple(spec.outputs)
        assert len(spec.outputs) == 21
        for name, port in spec.outputs.items():
            if name.startswith("next_"):
                assert port == spec.inputs[name.removeprefix("next_")]
        ports = [stage.layer_ports for stage in spec.program.following if stage.layer_ports]
        for pair, length in zip(ports, lengths, strict=True):
            assert pair.key.shape == pair.value.shape == (1, 16, length, 64)
    enc, dec = (
        {key for binding in spec.registry.parameter_bindings.values() for key in binding.sources}
        for spec in (encoder, decoder)
    )
    assert not any(key.startswith(("decoder.", "quantizer.post_module.", "quantizer.upsample.")) for key in enc)
    assert not any(key.startswith(("encoder.", "quantizer.pre_module.", "quantizer.downsample.")) for key in dec)
    assert enc & dec == {f"quantizer.projected_codebooks.{i}.weight" for i in range(9)}
    registry = BindingRegistry.merge((encoder.registry, decoder.registry))
    resolver = pipe.create_resolver("codec", registry, tmp_path / "cache")
    assert not resolver.reads and "_state" not in vars(resolver)
    assert {group.bits for group, _ in resolver.quantized.values()} == {8}


def _codec_session(root, module, prefix, inputs, output_count=1, *, layer_ports=None):
    from tiiny_export.exporters.tts.fish_drama3.craft.weights import Drama3CodecWeightResolver

    builder = tir.GraphBuilder(inputs)
    bindings = craft.nn.ModelBindings()
    stage = bindings.bind_model(module, prefix=prefix, layer_ports=layer_ports)
    result = builder.call(stage, *builder.inputs, outputs=output_count)
    outputs = (result,) if output_count == 1 else result
    program = builder.build({f"out_{i}": h for i, h in enumerate(outputs)})
    resolver = Drama3CodecWeightResolver(root, bindings.finish())
    return craft.Session(craft.WeightStore(resolver), dtype=torch.float32), program


@torch.no_grad()
def test_rvq_search_and_decode(tmp_path):
    from tiiny_export.exporters.tts.fish_drama3.craft.codec import StreamingRVQEncoder, StreamingRVQEntry

    rng = torch.Generator().manual_seed(153)
    hidden = torch.randn(1, 64, 1024, generator=rng)
    norm = torch.rand(1024, generator=rng)
    residual = F.rms_norm(hidden, (1024,), norm, eps=1e-5)
    weights = {"quantizer.pre_module.norm.weight": norm}
    ids, tables = [], []
    for i in range(10):
        path = "quantizer.semantic_quantizer.quantizers.0" if i == 0 else f"quantizer.quantizer.quantizers.{i - 1}"
        book = torch.randn(4096 if i == 0 else 1024, 8, generator=rng)
        weights[f"{path}.codebook.weight"] = book
        for name, shape in (("in_proj", (8, 1024)), ("out_proj", (1024, 8))):
            weights[f"{path}.{name}.weight"] = torch.randn(*shape, 1, generator=rng) * 0.02
            weights[f"{path}.{name}.bias"] = torch.randn(shape[0], generator=rng) * 0.01
        projected = F.linear(residual, weights[f"{path}.in_proj.weight"].squeeze(-1), weights[f"{path}.in_proj.bias"])
        scores = F.normalize(projected, dim=-1) @ F.normalize(book, dim=-1).T
        index = scores.argmax(-1)
        ids.append(index)
        table = F.linear(book, weights[f"{path}.out_proj.weight"].squeeze(-1), weights[f"{path}.out_proj.bias"])
        tables.append(table)
        residual = residual - table[index]
    torch.save({"state_dict": {"generator." + k: v for k, v in weights.items()}}, tmp_path / "codec.pth")
    session, program = _codec_session(
        tmp_path, StreamingRVQEncoder(chunk_size=64), "quantizer", {"hidden": tir.TensorSpec((1, 64, 1024))}
    )
    codes = session.run(program, hidden)
    torch.testing.assert_close(codes, torch.stack(ids, 1).int())
    sample = codes[:, :, :8].clone()
    sample[:, 0, 0] = 4095
    sample[:, 1:, 0] = 4095
    session, program = _codec_session(
        tmp_path, StreamingRVQEntry(chunk_size=8), "quantizer", {"codes": tir.TensorSpec((1, 10, 8), "int32")}
    )
    decoded = session.run(program, sample)
    expected = sum(table[sample[:, i].clamp_max(len(table) - 1)] for i, table in enumerate(tables))
    torch.testing.assert_close(decoded, expected)
    assert (sample[:, :, 0] == 4095).all()


def test_rvq_uses_normalized_search_but_original_reconstruction(tmp_path):
    from tiiny_export.exporters.tts.fish_drama3.craft.weights import Drama3CodecWeightResolver

    prefix = "quantizer.semantic_quantizer.quantizers.0"
    book = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    weights = {f"{prefix}.codebook.weight": book, "quantizer.quantizer.quantizers.8.codebook.weight": book.flip(0)}
    for name in ("in_proj", "out_proj"):
        weights[f"{prefix}.{name}.weight_v"] = torch.eye(2).unsqueeze(-1)
        weights[f"{prefix}.{name}.weight_g"] = torch.tensor([2.0, 3.0]).reshape(2, 1, 1)
        weights[f"{prefix}.{name}.bias"] = torch.tensor([1.0, 2.0])
    torch.save(weights, tmp_path / "codec.pth")
    resolver = Drama3CodecWeightResolver(tmp_path, craft.nn.ModelBindings().finish())
    search = np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(resolver._read("quantizer.normalized_codebooks.0.weight"), search)
    np.testing.assert_allclose(resolver._read("quantizer.normalized_codebooks.9.weight"), search[::-1])
    np.testing.assert_allclose(resolver._read(f"{prefix}.in_proj.weight"), np.diag([2.0, 3.0]))
    np.testing.assert_allclose(resolver._read("quantizer.projected_codebooks.0.weight"), [[7, 14], [1, 8]])


@pytest.mark.parametrize("decode", [False, True])
@torch.no_grad()
def test_dac_two_blocks_match_continuous_convolution(tmp_path, decode):
    """Check streaming boundaries, including the native 96-channel decoder output."""
    from tiiny_craft.weights.policy import QuantizationPolicy
    from tiiny_export.exporters.tts.fish_drama3.craft.codec import DACDownsampleBlock, DACUpsampleBlock

    rng = torch.Generator().manual_seed(42)
    state = {}
    frames = 64
    channels = 96 if decode else 64
    dim = 192 if decode else 64
    prefix = "decoder.model.4.block" if decode else "encoder.block.1.block"

    def snake(x, path):
        alpha = torch.rand(1, x.shape[1], 1, generator=rng) + 0.25
        state[path + ".alpha"] = alpha
        return x + torch.sin(alpha * x).square() / (alpha + 1e-9)

    def conv(x, path, kernel, dilation=1, stride=1, transpose=False):
        out = channels if transpose else x.shape[1] * stride
        weight = (
            torch.randn((x.shape[1], out, kernel) if transpose else (out, x.shape[1], kernel), generator=rng) * 0.01
        )
        bias = torch.randn(out, generator=rng) * 0.01
        state[path + ".conv.parametrizations.weight.original0"] = weight.norm(dim=(1, 2), keepdim=True)
        state[path + ".conv.parametrizations.weight.original1"] = weight
        state[path + ".conv.bias"] = bias
        if transpose:
            return F.conv_transpose1d(x, weight, bias, stride=stride)[..., : x.shape[-1] * stride]
        left = (kernel - 1) * dilation + 1 - stride
        return F.conv1d(F.pad(x, (left, 0)), weight, bias, stride=stride, dilation=dilation)

    x = torch.randn(1, dim, 2 * frames, generator=rng) * 0.25
    y = x
    if decode:
        y = conv(snake(y, prefix + ".0"), prefix + ".1", 4, stride=2, transpose=True)
    for index, dilation in enumerate((1, 3, 9), start=2 if decode else 0):
        block = f"{prefix}.{index}.block"
        z = conv(snake(y, block + ".0"), block + ".1", 7, dilation=dilation)
        y = y + conv(snake(z, block + ".2"), block + ".3", 1)
    if not decode:
        y = conv(snake(y, prefix + ".3"), prefix + ".4", 4, stride=2)

    torch.save(state, tmp_path / "codec.pth")
    if decode:
        model = DACUpsampleBlock(3, frames, QuantizationPolicy())
        shapes = [(192, 1), (96, 6), (96, 18), (96, 54)]
    else:
        model = DACDownsampleBlock(0, frames, QuantizationPolicy())
        shapes = [(64, 6), (64, 18), (64, 54), (64, 2)]
    cache = [torch.zeros(1, c, n) for c, n in shapes]
    inputs = {
        "x": tir.TensorSpec((1, dim, frames)),
        **{f"state_{i}": tir.TensorSpec(tuple(t.shape)) for i, t in enumerate(cache)},
    }
    session, program = _codec_session(tmp_path, model, prefix, inputs, 5)
    outputs = []
    for chunk in x.chunk(2, dim=-1):
        h, *cache = session.run(program, chunk.contiguous(), data_inputs=tuple(cache))
        outputs.append(h)
    result = torch.cat(outputs, dim=-1)
    torch.testing.assert_close(result, y, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_codec_sliding_attention_matches_full_sequence(tmp_path):
    """Three 64-frame calls cross the 128-frame attention window."""
    from tiiny_export.exporters.common.craft import CachePorts, kv_cache_ports
    from tiiny_export.exporters.tts.fish_drama3.craft.codec import CodecEncoder

    model = CodecEncoder(chunk_size=64, attention_bits=8, ffn_bits=8, head_bits=8, act_bits=8)
    shape = (1, 16, 192, 64)
    inputs = {
        "hidden": tir.TensorSpec((1, 64, 1024)),
        "mask": tir.TensorSpec((1, 1, 64, 192)),
        "valid": tir.TensorSpec((1,), "int32"),
        "current": tir.TensorSpec((1,), "int32"),
    }
    rng = torch.Generator().manual_seed(613)

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=rng) * 0.01

    weights = {
        "attention.wqkv.weight": matrix(3072, 1024),
        "attention.wo.weight": matrix(1024, 1024),
        "feed_forward.w1.weight": matrix(3072, 1024),
        "feed_forward.w3.weight": matrix(3072, 1024),
        "feed_forward.w2.weight": matrix(1024, 3072),
        "attention_norm.weight": torch.ones(1024),
        "ffn_norm.weight": torch.ones(1024),
        "attention_layer_scale.gamma": torch.full((1024,), 0.7),
        "ffn_layer_scale.gamma": torch.full((1024,), 0.3),
    }
    torch.save(weights, tmp_path / "codec.pth")
    session, program = _codec_session(tmp_path, model.layers[0], "", inputs, layer_ports=kv_cache_ports(shape))
    x = torch.randn(1, 192, 1024, generator=rng)
    angles = torch.outer(torch.arange(192), 1 / (10000 ** (torch.arange(0, 64, 2).float() / 64)))

    def rotate(t):
        pairs = torch.view_as_complex(t.reshape(1, 192, 16, 32, 2))
        freq = torch.stack((angles.cos(), angles.sin()), -1).bfloat16().float()
        return torch.view_as_real(pairs * torch.view_as_complex(freq)[:, None]).flatten(-2).transpose(1, 2)

    q, k, v = F.linear(F.rms_norm(x, (1024,), eps=1e-5), weights["attention.wqkv.weight"]).chunk(3, -1)
    positions = torch.arange(192)
    delta = positions[:, None] - positions
    visible = (delta >= 0) & (delta < 128)
    y = F.scaled_dot_product_attention(
        rotate(q), rotate(k), v.reshape(1, 192, 16, 64).transpose(1, 2), attn_mask=visible
    )
    y = x + 0.7 * F.linear(y.transpose(1, 2).reshape_as(x), weights["attention.wo.weight"])
    z = F.rms_norm(y, (1024,), eps=1e-5)
    ff = F.silu(F.linear(z, weights["feed_forward.w1.weight"])) * F.linear(z, weights["feed_forward.w3.weight"])
    expected = y + 0.3 * F.linear(ff, weights["feed_forward.w2.weight"])
    cache = CachePorts(torch.zeros(shape), torch.zeros(shape))
    for past in (0, 64, 128):
        start = max(0, past - 127)
        mask = F.pad(visible[past : past + 64, start:], (0, start))
        additive = torch.zeros(64, 192).masked_fill(~mask, -65504.0)
        result = session.run(
            program,
            x[:, past : past + 64],
            data_inputs=(
                additive[None, None],
                torch.tensor([past], dtype=torch.int32),
                torch.tensor([64], dtype=torch.int32),
            ),
            stage_inputs={1: tir.StageInputs(layer_inputs=(cache,))},
        )
        torch.testing.assert_close(result, expected[:, past : past + 64], atol=1e-5, rtol=1e-5)


def test_codec_checkpoint_precedence(tmp_path):
    from tiiny_export.exporters.tts.fish_drama3.craft.weights import Drama3CodecWeightResolver

    registry = craft.nn.ModelBindings().finish()
    root = tmp_path / "drama-3"
    root.mkdir()
    sibling = tmp_path / "s2-pro"
    sibling.mkdir()
    alternate = tmp_path / "alternate.pth"
    name = "encoder.block.0.conv.bias"
    torch.save({name: torch.tensor([1.0])}, sibling / "codec.pth")
    assert Drama3CodecWeightResolver(root, registry).read_checkpoint(name).item() == 1.0
    torch.save({name: torch.tensor([2.0])}, root / "codec.pth")
    assert Drama3CodecWeightResolver(root, registry).read_checkpoint(name).item() == 2.0
    torch.save({name: torch.tensor([3.0])}, alternate)
    resolver = Drama3CodecWeightResolver(root, registry, codec_path=alternate)
    assert resolver.read_checkpoint(name).item() == 3.0
    with pytest.raises(FileNotFoundError):
        Drama3CodecWeightResolver(root, registry, codec_path=tmp_path / "missing.pth").read_checkpoint(name)
