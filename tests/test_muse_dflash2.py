"""Exercise DFlash-2 contracts without an accelerator or a model download."""

from types import SimpleNamespace

import pytest
import torch

from scripts.muse_glimmer.check_export import check_draft
from scripts.muse_glimmer.dflash import Assistant, DFlash, width_for
from scripts.muse_glimmer.dflash_cache import WIDTHS, CacheBindings
from tiiny_export.cli import _build_exporter_kwargs, build_parser
from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.llm.muse_glimmer.exporter import create_exporter
from tiiny_export.exporters.llm.muse_glimmer.specs import DRAFT_BUCKETS, SHORT, parse_context


MODEL = "muse_glimmer_1_5_30b"


def exporter(tmp_path, *args):
    ns = build_parser().parse_args(["--model-type", MODEL, *args, "list-stages"])
    options = _build_exporter_kwargs(ns, str(tmp_path))
    return create_exporter(
        MODEL, project_root=str(tmp_path), model_dir=str(tmp_path), work_dir="work", output_dir="out", **options
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (None, 65536),
        ("64K", 65536),
        ("98304", 98304),
        ("128k", 131072),
        ("192K", 196608),
        ("256K", 262144),
        ("262144", 262144),
    ],
)
def test_custom_context(tmp_path, text, expected):
    exp = exporter(tmp_path, *(() if text is None else ("--context-length", text)))
    assert exp.config.context_length == expected
    vision, target = exp._build_craft_groups()
    assert target.params["context_length"] == expected
    assert target.components == ("llm",)
    assert not target.params["draft"]


@pytest.mark.parametrize("invalid", ["", "1K", "2048", "2303", "65535", "256.0K", "262145", "257K", "-1", "1M"])
def test_invalid_context(invalid):
    with pytest.raises(ValueError, match="context"):
        parse_context(invalid)


@pytest.mark.parametrize(("flag", "value"), [("--context-length", "128K"), ("--dflash2", "draft")])
def test_registry_rejects_unrelated_models_and_missing_assistant(tmp_path, flag, value):
    from tiiny_export.exporters.registry import create_exporter as create

    ns = build_parser().parse_args(["--model-type", "qwen3_0.6b", flag, value, "list-stages"])
    options = _build_exporter_kwargs(ns, str(tmp_path))
    with pytest.raises(ValueError, match=f"does not support {flag}"):
        create(
            "qwen3_0.6b",
            project_root=str(tmp_path),
            work_dir="work",
            output_dir="out",
            model_dir=str(tmp_path),
            exporter_kwargs=options,
        )
    with pytest.raises(ValueError, match="assistant directory"):
        exporter(tmp_path, "--dflash2", "missing")


def test_draft_manifest_and_missing_width(tmp_path):
    root = tmp_path / "draft"
    root.mkdir()
    (root / "config.json").write_text("{}")
    (root / "model.safetensors").touch()
    exp = exporter(tmp_path, "--context-length", "256K", "--dflash2", "draft")
    vision, target, assistant = exp._build_craft_groups()
    assert target.components == ("llm", *DRAFT_BUCKETS)
    assert assistant.params["model_dir"] == str(root.resolve())
    registry = ArtifactRegistry()

    def record(name, widths):
        group = "llm" if name in DRAFT_BUCKETS else name
        asset = {"shortlist": "draft_tokens.safetensors", "assistant": "draft_codebooks.safetensors"}.get(name)
        registry.record_craft_component(
            name,
            hmms={n: f"{name}_{n}.hmm" for n in widths},
            ports={n: f"{name}_{n}.json" for n in widths},
            index=f"{group}/weights.bin.json",
            data=f"{group}/weights.bin",
            assets={asset: asset} if asset else {},
            request={},
        )

    for spec in exp._build_component_specs():
        record(spec.name, [b.key for b in spec.buckets])
    config = exp._build_config(registry)
    assert config["context_length"] == 262144
    assert set(config["weight_manifests"]) == {"llm", "assistant", "vision_encoder"}
    assert config["dflash2"]["graphs"]["rolling"]["8"]["ports"] == "rolling_8.json"
    assert config["dflash2"]["codebooks"] == "draft_codebooks.safetensors"
    record("repair", (2, 3, 4, 6))
    with pytest.raises(RuntimeError, match=r"repair\[8\]"):
        exp._build_config(registry)


class Scripted(DFlash):
    """The target always counts up. The first block can reject any guess."""

    def __init__(self, width, correct, prompt=63, context=65536):
        self.model = SimpleNamespace(context_length=context, eos_ids=set())
        self.scratch = context - 192
        self.widths = {"verify": [width], "rolling": [width]}
        self.calls = []
        self.writes = []
        self.clears = 0
        self.prompt = prompt

        def propose(anchor):
            guesses = list(range(anchor + 1, anchor + 8))
            if not self.calls and correct < width - 1:
                guesses[correct] = 99
            return guesses, [1] * 7

        self.assistant = SimpleNamespace(propose=propose, filled=1, append=lambda states, n: self.writes.append(n))

    def session(self, name, width):
        return name

    def step(self, token, past):
        assert past == self.prompt + token - 1
        return torch.eye(32)[token + 1]

    def save_tail(self, past, w):
        assert past + w <= self.scratch

    def clear_tail(self):
        self.clears += 1

    def eval_block(self, parent, block, past, rank):
        assert past == self.prompt + block[0] - 1
        self.calls.append((parent, past, len(block)))
        winners = [t + 1 for t in block]
        if rank:
            return {"winners": winners}
        return {"logits": torch.eye(128)[winners][None]}

    def rollback(self, parent, past, width, count):
        assert self.calls[-1] == (parent, past, width)
        assert 1 <= count <= width

    def run(self, limit, sampler=None):
        return list(self.tokens(torch.zeros(1, self.prompt), torch.eye(32)[1], limit, sampler))


@pytest.mark.parametrize(("width", "correct"), [(w, n) for w in SHORT for n in range(w)])
@pytest.mark.parametrize("sampling", [False, True])
def test_each_rejection_and_bonus_token(width, correct, sampling):
    engine = Scripted(width, correct)
    draws = []

    def sample(scores, ids):
        draws.append(int(scores.argmax()))
        return scores.argmax()

    expected = list(range(1, 18))
    assert engine.run(17, sample if sampling else None) == expected
    assert engine.writes[0] == correct + 1
    assert draws == (expected if sampling else [])


def test_switch_to_ordered_and_decode_final_pages():
    engine = Scripted(2, 1, prompt=2046)
    assert engine.run(6) == [1, 2, 3, 4, 5, 6]
    assert [name for name, _, _ in engine.calls] == ["verify", "rolling", "rolling"]
    for context in (65536, 131072, 262144):
        engine = Scripted(2, 1, prompt=context - 194, context=context)
        assert engine.run(6) == [1, 2, 3, 4, 5, 6]
        assert len(engine.calls) == 1 and engine.clears == 1
        engine = Scripted(2, 1, prompt=context - 4, context=context)
        assert engine.run(4) == [1, 2, 3, 4] and not engine.calls
        with pytest.raises(ValueError, match="limit"):
            engine.run(5)


def test_stop_and_budget_do_not_consume_guesses():
    engine = Scripted(8, 7)
    engine.model.eos_ids = {4}
    assert engine.run(12) == [1, 2, 3]
    assert engine.run(1) == [1]
    assert width_for([1] * 7, SHORT) == 8
    assert width_for([0] * 7, SHORT) == 2


@pytest.mark.parametrize("context", [65536, 131072, 262144])
@pytest.mark.parametrize(("past", "width", "size"), [(64, 2, 64), (56, 8, 64), (63, 8, 128)])
def test_restore_then_replay_consumed_rows(context, past, width, size):
    cache = CacheBindings()
    cache.scratch = context - 192
    cache.global_v = ["v"]
    cache.replay_zeros = {}
    copied = []
    replay = []
    cache.regular = SimpleNamespace(copy_input_slice=lambda *args: copied.append(args))

    def play(inputs, outputs):
        replay.append((inputs["past"].item(), inputs["idx"].item()))

    cache.bind_repair = lambda parent, w: SimpleNamespace(run_named=play)
    start = past // 64 * 64
    cache.save_tail(past, width)
    cache.rollback(None, past, width, 1)
    assert copied == [("v", 2, start, context - 128, size), ("v", 2, context - 128, start, size)]
    assert replay == [(past, 0)]
    cache.clear_tail()
    assert copied[-2:] == [("v", 2, context - 192, offset, 64) for offset in (context - 128, context - 64)]
    with pytest.raises(ValueError, match="span"):
        cache.save_tail(context - 193, width)


@pytest.mark.parametrize("rolling", [False, True])
def test_two_row_verifier_vs_serial_target(tmp_path, rolling):
    """Exercise both cache routing schemes with a reduced four-layer checkpoint."""
    import json

    from safetensors.torch import save_file

    craft = pytest.importorskip("tiiny_craft")
    tir = pytest.importorskip("tiiny_ir")
    hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    from tiiny_export.exporters.common.craft import CachePorts, QuantPrecision
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_export.exporters.llm.muse_glimmer.craft.graph import build_verify
    from tiiny_export.exporters.llm.muse_glimmer.craft.model import TextConfig

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        config = hf.MuseGlimmerTextConfig(
            hidden_size=128,
            intermediate_size=256,
            vocab_size=256,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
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
        head = torch.randn(256, 128) * 0.04
        state = {"model.language_model." + k: v for k, v in model.state_dict().items()}
        save_file(dict(state, **{"lm_head.weight": head}), tmp_path / "model.safetensors")
        (tmp_path / "config.json").write_text(json.dumps(dict(model_type="muse_glimmer", text_config=config.to_dict())))
        cfg = TextConfig.load(tmp_path)
        program, reg = build_verify(cfg, 2, 128, QuantPrecision(4, 4, 4, cache_hmfp=True), rolling=rolling)
        session = craft.Session(craft.WeightStore(CraftWeightResolver(tmp_path, reg)), dtype=torch.float32)
        caches = [CachePorts(torch.zeros(1, 1, 128, 64), torch.zeros(1, 1, 128, 64)) for _ in cfg.layer_types]
        route = iter(
            c
            for c, kind in zip(caches, cfg.layer_types, strict=True)
            for _ in range(2 if rolling or kind == "full_attention" else 1)
        )
        inputs = {
            i: tir.StageInputs([next(route) for _ in range(layer.steps)])
            for i, layer in enumerate((program, *program.following))
            if layer.layer_ports is not None
        }
        ids = torch.randint(3, 255, (1, 20))

        def scalar(n):
            return torch.tensor([n], dtype=torch.int32)

        for past in range(0, 20 if rolling else 16, 2):
            valid = torch.arange(16)[None, :] <= torch.arange(2)[:, None] + past
            mask = torch.where(valid, 0.0, -65504.0)[None, None]
            args = (
                (scalar(1), scalar(past), mask[:, :, :1], scalar(past + 1), mask[:, :, 1:])
                if rolling
                else (scalar(1), scalar(past), scalar(past + 1), scalar(2), valid.float().view(1, 2, 16, 1), mask)
            )
            output = session.run(
                program, model.embed_tokens.weight[ids[:, past : past + 2]], stage_inputs=inputs, data_inputs=args
            )
            truth = model(ids[:, : past + 2], use_cache=False).last_hidden_state[:, -2:]
            logits = torch.nn.functional.linear(truth, head)
            cap = cfg.final_logit_softcapping
            target = (logits * (cfg.output_multiplier / cap)).tanh() * cap
            scores = output["logits"] if isinstance(output, dict) else output[-1]
            torch.testing.assert_close(scores, target, atol=1e-5, rtol=1e-5)


def test_widths_follow_export_buckets_and_reject_partial_packages(tmp_path):
    assert WIDTHS == {name: list(widths) for name, widths in {**DRAFT_BUCKETS, "assistant": (16,)}.items()}
    graphs = {name: {str(w): {} for w in widths} for name, widths in WIDTHS.items()}
    del graphs["repair"]["8"]
    with pytest.raises(ValueError, match="Incomplete"):
        DFlash(SimpleNamespace(prefill=None, config={"dflash2": {"graphs": graphs}}))
    with pytest.raises(ValueError, match="Incomplete"):
        check_draft(tmp_path, {"graphs": graphs}, 65536, {})


def test_prefill_starts_from_clean_caches():
    calls = []
    engine = object.__new__(DFlash)
    engine.regular = SimpleNamespace(reset_caches=lambda: calls.append("caches"))
    engine.assistant = SimpleNamespace(
        context=176, reset=lambda: calls.append("history"), append=lambda states, n: calls.append(n)
    )
    engine.widths = {"draft_prefill": [128, 192, 256]}
    session = SimpleNamespace(
        run_named=lambda inputs, outputs: {"logits": "scores"},
        get_output_slice=lambda key, axis, offset, n: torch.zeros(1, n, 4),
    )
    engine.session = lambda name, width: session
    engine.model = SimpleNamespace(embedding_weight=torch.zeros(10, 4), _attention_mask=lambda w, p: None)
    for _ in range(2):
        assert engine.prefill(torch.zeros(1, 5, dtype=torch.long)) == "scores"
    assert calls == ["caches", "history", 5] * 2


class AssistantSession:
    def __init__(self, hidden):
        self.shapes = {"taps": (1, 176, 5 * hidden), "hidden": (1, 16, hidden), "mask": (1, 1, 16, 192)}
        self.taps = torch.zeros(self.shapes["taps"])
        self.bound = set()
        self.runs = []
        self.model = SimpleNamespace(get_dev_input=lambda name: name)
        self.port_map = SimpleNamespace(resolve_input=lambda name: name)

    def input_shape(self, name):
        return self.shapes[name]

    def set_runtime_input(self, name, value):
        assert name == value
        self.bound.add(name)

    def zero_input(self, name):
        self.taps.zero_()

    def set_input_slice(self, name, axis, offset, value):
        assert (name, axis) == ("taps", 1)
        self.taps[:, offset : offset + value.shape[1]] = value

    def run_named(self, inputs, outputs):
        if "hidden" in inputs and inputs["hidden"].shape[1] == 7:
            return {"scores": torch.arange(112.0), "candidates": torch.arange(112) % 16}
        assert "taps" in self.bound and "taps" not in inputs
        self.runs.append(inputs)
        return {"proposal": torch.zeros(1, 7, self.shapes["hidden"][2]), "gate": torch.zeros(7 * 256)}


def test_assistant_history_wraps_with_matching_positions(tmp_path):
    from safetensors.torch import save_file

    hidden = 8
    save_file({"tokens": torch.arange(49152) % 64}, tmp_path / "tokens.safetensors")
    save_file(
        {k: torch.zeros(64, 256, dtype=torch.float16) for k in ("predecessor_codebook", "successor_codebook")},
        tmp_path / "codes.safetensors",
    )
    model = SimpleNamespace(
        config={"dflash2": {"codebooks": "codes.safetensors", "tokens": "tokens.safetensors"}},
        model_dir=tmp_path,
        embedding_weight=torch.zeros(202048, hidden, dtype=torch.float16),
    )
    main = AssistantSession(hidden)
    assistant = Assistant(model, lambda name, width: main)
    assistant.reset()
    assert len(assistant.propose(3)[0]) == 7 and len(assistant.propose(3)[0]) == 7

    def features(start, count):
        rows = torch.arange(start, start + count, dtype=torch.float32)[None, :, None].expand(1, count, hidden)
        return {f"tap_{i}": rows for i in (1, 13, 25, 37, 49)}

    assistant.append(features(0, 100), 100)
    assistant.propose(3)
    assert (main.runs[-1]["mask"][0, 0, 0, 100:176] < 0).all() and not main.runs[-1]["mask"][..., :100].any()
    assistant.append(features(100, 100), 100)
    assert (assistant.pointer, assistant.filled) == (24, 176)
    assistant.propose(3)
    oldest = 200 - 176
    positions = main.taps[0, :, 0].long()
    assert sorted(positions.tolist()) == list(range(oldest, 200))
    cos = main.runs[-1]["cos"][0, 0]
    torch.testing.assert_close(cos[:176], assistant.cos[0, 0, positions - oldest])
    torch.testing.assert_close(cos[176:], assistant.cos[0, 0, 176:])
    assert not main.runs[-1]["mask"].any()


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("width", [3, 4, 6, 8])
def test_split_output_head_matches_one_reduction(tmp_path, width, bits):
    pytest.importorskip("tiiny_craft")
    tir = pytest.importorskip("tiiny_ir")
    from safetensors.torch import save_file

    import tiiny_craft as craft
    from tiiny_craft import nn
    from tiiny_craft.ops.ssfp_linear import SSFPLinear
    from tiiny_craft.ops.tensor import Slice
    from tiiny_craft.weights import SSFPLinearWeights
    from tiiny_export.exporters.common.craft.weights import CraftWeightResolver
    from tiiny_export.exporters.llm.muse_glimmer.craft.model import Head, TextConfig
    from tiiny_export.exporters.llm.muse_glimmer.craft.verifier import BlockHead

    class Reference(Head):
        def __init__(self, cfg, bits):
            super().__init__(cfg, bits)
            self.full = SSFPLinear(cfg.hidden_size, cfg.vocab_size, bits)
            self.all = Slice(0, 0, cfg.hidden_size // 64)

        def forward(self, h: craft.Tensor) -> craft.Tensor:
            mantissa, scale = self.lm_head.weight.value()
            scores = self.full(self.norm(h), SSFPLinearWeights(self.all(mantissa), self.all(scale), None))
            return craft.mul(craft.tanh(craft.mul(scores, self.factor)), self.cap)

    cfg = TextConfig(
        hidden_size=256,
        intermediate_size=256,
        vocab_size=320,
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
    gen = torch.Generator().manual_seed(11)
    save_file(
        {
            "lm_head.weight": (torch.randn(320, 256, generator=gen) * 0.05).bfloat16(),
            "model.language_model.norm.weight": (torch.randn(256, generator=gen) * 0.1).bfloat16(),
        },
        tmp_path / "model.safetensors",
    )
    hidden = torch.randn(1, width, 256, generator=gen)
    results = []
    for head in (BlockHead(cfg, bits, width), Reference(cfg, bits)):
        bindings = nn.ModelBindings()
        graph = tir.GraphBuilder({"hidden": tir.TensorSpec((1, width, 256))})
        graph = graph.build({"logits": graph.call(bindings.bind_model(head), graph.inputs[0], outputs=1)})
        resolver = CraftWeightResolver(tmp_path, bindings.finish())
        store = craft.WeightStore(
            lambda key: resolver(key) if key in resolver.quantized else resolver.read_checkpoint(key)
        )
        output = craft.Session(store, dtype=torch.float32).run(graph, hidden)
        results.append(output["logits"] if isinstance(output, dict) else output)
    assert results[0].shape == (1, width, 320)
    torch.testing.assert_close(results[0], results[1], atol=1e-4, rtol=1e-4)


class Table:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = shape, dtype

    def get_shape(self):
        return list(self.shape)

    def get_dtype(self):
        return self.dtype


class Assets:
    def __init__(self, tokens, codebook_shape=(202048, 256)):
        self.tokens = tokens
        self.codebook_shape = codebook_shape

    def __call__(self, path, framework):
        self.path = path
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_tensor(self, key):
        return self.tokens

    def keys(self):
        return ["predecessor_codebook", "successor_codebook"]

    def get_slice(self, key):
        return Table(self.codebook_shape, "F16")


def draft_ports(component, width, *, axis=2, drop=0):
    from scripts.muse_glimmer.dflash_cache import G

    w = int(width)
    pairs = {"draft_prefill": [1] * 52, "repair": [1] * 13}.get(component)
    if pairs is None:
        pairs = [w if component == "rolling" or i in G else 1 for i in range(52)]
    if component == "repair":
        layers = [(True, 1)] * 13
    else:
        layers = [(i in G, n) for i, n in enumerate(pairs)]
    ports, layouts = [], {}
    for packed, n in layers:
        for _ in range(n):
            for role in ("k", "v"):
                name = f"arg{len(ports)}"
                ports.append((role, name, {"shape": [1, 2, 65536, 128]}))
                if packed:
                    pack = axis if role == "v" else 3
                    layouts[name] = {"role": role, "pack_axis": pack, "strides": [0, 0, 128, 1]}
    if drop:
        del layouts[next(name for name, layout in layouts.items() if layout["role"] == "v")]
    return SimpleNamespace(cache_ports=ports, cache_layouts=layouts)


@pytest.mark.parametrize(("axis", "drop", "message"), [(2, 0, None), (3, 0, "packed V"), (2, 1, "cache ports")])
def test_package_checker_requires_every_packed_value_cache(tmp_path, monkeypatch, axis, drop, message):

    import scripts.muse_glimmer.check_export as checker

    graphs = {
        name: {str(w): {"path": f"{name}{w}.hmm", "ports": f"{name}:{w}"} for w in ws} for name, ws in WIDTHS.items()
    }

    def ports(path):
        name, width = path.name.split(":")
        if name in ("verify", "rolling", "draft_prefill", "repair"):
            return draft_ports(name, width, axis=axis, drop=drop)
        return SimpleNamespace(cache_ports=[], cache_layouts={})

    monkeypatch.setattr(checker, "load_port_map", ports)
    monkeypatch.setattr(checker, "safe_open", Assets(torch.arange(49152)))
    draft = dict(graphs=graphs, tokens="tokens", codebooks="codes")
    packages = {}
    if message is None:
        check_draft(tmp_path, draft, 65536, packages)
        assert len(packages["llm"]) == sum(len(ws) for name, ws in WIDTHS.items() if name != "assistant")
        monkeypatch.setattr(
            checker, "load_port_map", lambda path: draft_ports("repair", 1) if "rank" in path.name else ports(path)
        )
        with pytest.raises(ValueError, match="rank must not bind"):
            check_draft(tmp_path, draft, 65536, {})
        monkeypatch.setattr(checker, "load_port_map", ports)
        monkeypatch.setattr(checker, "safe_open", Assets(torch.arange(49152) % 7))
        with pytest.raises(ValueError, match="shortlist"):
            check_draft(tmp_path, draft, 65536, {})
        monkeypatch.setattr(checker, "safe_open", Assets(torch.arange(49152), (202048, 128)))
        with pytest.raises(ValueError, match="table"):
            check_draft(tmp_path, draft, 65536, {})
    else:
        with pytest.raises(ValueError, match=message):
            check_draft(tmp_path, draft, 65536, packages)


def test_smoke_rejects_draft_for_images():
    from scripts.muse_glimmer.smoke import run

    with pytest.raises(ValueError, match="text requests"):
        run("unused", "prompt", object(), 4, use_draft=True)
