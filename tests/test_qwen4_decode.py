import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.qwen4_decode.benchmark import TimedDevice, summary
from scripts.qwen4_decode.decode import Decode, lookup_token, select_profile


@pytest.fixture
def components(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tiiny_export/vendor/tiiny_example"))
    from tiiny_example.common.runtime.craft import CraftSession
    from tiiny_example.common.runtime.ports import PortMap
    from tiiny_example.llm.qwen4_moe.ple import MmapQ4PLELookup

    return MmapQ4PLELookup, CraftSession, PortMap


def make_lookup(tmp_path, factory, ngram=3):
    heads = (ngram - 1) * 8
    rows = 97 * heads
    table = np.random.default_rng(71).integers(0, 256, (rows, 4, 18), dtype=np.uint8)
    table[:, :, :2] = np.array([0.0625], dtype="<f2").view(np.uint8)
    table.tofile(tmp_path / "table")
    meta = {
        "ngram_size": ngram,
        "heads_per_ngram": 8,
        "ngram_heads": heads,
        "ple_embed_dim": heads * 128,
        "head_dim": 128,
        "group_size": 32,
        "row_bytes": 72,
        "num_rows": rows,
        "eos_token_id": 5,
        "layer_multipliers": [1234567890123, 9876543210123, 135791113][:ngram],
        "ngram_heads_vocab_sizes": [97] * heads,
        "ngram_heads_offsets": [97 * k for k in range(heads)],
        "table_path": "table",
    }
    path = tmp_path / "ple_meta.json"
    path.write_text(json.dumps(meta))
    return factory(path), factory(path)


@pytest.mark.parametrize("ngram", [2, 3])
def test_exact_lookup(tmp_path, components, ngram):
    base, fast = make_lookup(tmp_path, components[0], ngram)
    sequence = [7, 8, 5, 9, 5, 5, 248319] + np.random.default_rng(81).integers(0, 248320, 128).tolist()
    for prompt in ([12, 0, 5], [5, 42], [41, 43], []):
        for ple in (base, fast):
            ple.reset()
            if prompt:
                ple.lookup(prompt)
        for token in sequence:
            assert torch.equal(base.lookup([token]), lookup_token(fast, token))
            np.testing.assert_array_equal(base.prev_tokens, fast.prev_tokens)


def gen_config(**options):
    params = dict(temperature=0, repetition_penalty=1, presence_penalty=0, frequency_penalty=0)
    return SimpleNamespace(**(params | options))


@pytest.mark.parametrize("option", ["temperature", "repetition_penalty", "presence_penalty", "frequency_penalty"])
def test_decisions_only_for_greedy(option):
    assert select_profile("decisions", gen_config(), 0) == "decisions"
    assert select_profile("decisions", gen_config(), 20) == "logits"
    assert select_profile("decisions", gen_config(**{option: 0.75}), 0) == "logits"
    with pytest.raises(ValueError):
        select_profile("dflash2", gen_config(), 0)


class Device:
    names = (
        "hidden",
        "time_position_ids",
        "height_position_ids",
        "width_position_ids",
        "valid",
        "current",
        "linear_mask",
        "ple_embedding",
        "ple_conv_in",
    )

    def __init__(self, role, compatible):
        self.outputs = (role, "ple_conv_out")
        self.compatible = compatible
        self.inputs = {"ple_conv_in": torch.zeros(1, 8192, 9, dtype=torch.float16)}
        self.results = {"ple_conv_out": torch.zeros_like(self.inputs["ple_conv_in"])}
        self.history = []

    def get_num_inputs(self):
        return len(self.names)

    def get_num_outputs(self):
        return len(self.outputs)

    def get_input_name(self, i):
        return self.names[i]

    def get_output_name(self, i):
        return self.outputs[i]

    def get_input_info(self, name):
        dtype = "float16" if name in ("ple_conv_in", "hidden", "ple_embedding", "linear_mask") else "int32"
        return SimpleNamespace(
            shape=(1, 8192, 9) if name == "ple_conv_in" else (1,), dtype=dtype, mem_size=147456, format=0
        )

    def get_output_info(self, name):
        info = self.get_input_info("ple_conv_in")
        info.format = int(not self.compatible)
        return info

    def set_input(self, name, value):
        if name == "ple_conv_in":
            self.inputs[name].copy_(torch.from_numpy(value))
        else:
            self.inputs[name] = torch.from_numpy(value).clone()

    def get_dev_input(self, name):
        return self.inputs[name]

    def set_dev_input(self, name, value):
        self.inputs[name] = value

    def get_dev_output(self, name):
        return self.results[name]

    def set_dev_output(self, name, value):
        self.results[name] = value

    def get_output(self, name):
        return self.results[name].clone()

    def run(self):
        src, dst = self.inputs["ple_conv_in"], self.results["ple_conv_out"]
        assert src.data_ptr() != dst.data_ptr()
        pos = int(self.inputs["time_position_ids"])
        assert pos == int(self.inputs["height_position_ids"]) == int(self.inputs["width_position_ids"])
        self.history.append((int(src[0, 0, 0]), pos, int(self.inputs["valid"])))
        torch.add(src, 1, out=dst)
        if self.outputs[0] == "decisions":
            self.results["decisions"] = torch.tensor([[7]], dtype=torch.int32)
        else:
            self.results["logits"] = torch.zeros(1, 1, 16, dtype=torch.float16)
            self.results["logits"][0, 0, 7] = 1

    def sync(self):
        pass


def session_for(components, output, compatible):
    dev = Device(output, compatible)
    port_map = components[2](
        {
            "inputs": dev.names,
            "graph_inputs": [[name, {}] for name in dev.names],
            "outputs": dev.outputs,
            "graph_results": dev.outputs,
        }
    )
    return components[1](TimedDevice(dev), port_map)


@pytest.mark.parametrize("profile", ["reference", "host", "logits", "decisions"])
@pytest.mark.parametrize("compatible", [True, False])
def test_ple_rotation_and_request_reset(tmp_path, components, profile, compatible):
    role = "decisions" if profile == "decisions" else "logits"
    session = session_for(components, role, compatible)
    ple, _ = make_lookup(tmp_path, components[0])
    model = SimpleNamespace(
        profile=profile,
        decode_profiles={profile: session},
        ple=ple,
        embedding_weight=torch.zeros(16, 2048, dtype=torch.float16),
    )
    for initial, steps in ((17, 3), (4, 2), (11, 1)):
        model.ple_conv_state = torch.full((1, 8192, 9), initial, dtype=torch.float16)
        ple.reset()
        decode = Decode(model, gen_config(), 0)
        session.model.seconds = 0.0
        decode.begin()
        for step in range(steps):
            result = decode.step(7, 10 + step, 20 + step)
            assert (result if isinstance(result, int) else int(result.argmax())) == 7
        stats = decode.finish([7] * (steps + 1))
        rotate = compatible and profile != "reference"
        assert stats["device_ple"] == rotate
        assert stats["steps"] == steps
        assert stats["upload_bytes"] == (8214 * steps) + 147456 * (1 if rotate else steps)
        assert stats["download_bytes"] == steps * ((4 if role == "decisions" else 32) + (0 if rotate else 147456))
        assert session.model.history[-steps:] == [(initial + s, 20 + s, 10 + s) for s in range(steps)]
        assert stats["run_sync_and_state_s"] >= session.model.seconds > 0


def test_report_flags_variance_and_token_mismatch():
    rows = []
    for speed in (10, 10, 10, 10, 20):
        row = dict(
            tokens_per_second=speed, steps=2, first_text_s=1, wall_s=2, decode_s=1, matches_reference=speed == 10
        )
        for key in (
            "inputs_s",
            "upload_and_setup_s",
            "run_sync_s",
            "run_sync_and_state_s",
            "download_s",
            "ple_swap_s",
            "other_s",
        ):
            row[key] = 0.1
        rows.append(row)
    result = summary(rows)
    assert result["noisy"] and not result["matches_reference"]
    assert result["tokens_per_second"]["median"] == 10
    assert result["median_ms_per_step"]["run_sync_s"] == 50


@pytest.mark.parametrize(
    "key,value",
    [
        ("top_p", 1.0),
        ("temperature", 0.0),
        ("top_k", 32),
        ("min_p", 0.1),
        ("repetition_penalty", 1.1),
        ("presence_penalty", 0.4),
        ("frequency_penalty", 0.2),
    ],
)
def test_compact_sampler_requires_compatible_settings(key, value):
    from scripts.qwen4_decode.fast_decode import eligible

    config = gen_config(temperature=0.7, top_p=0.95, top_k=20, min_p=0)
    assert eligible(config)
    setattr(config, key, value)
    assert not eligible(config)


@pytest.mark.parametrize("problem", ["nan", "out_of_order", "tie", "repeat", "range", "float_ids", "cutoff"])
def test_invalid_or_ambiguous_shortlist_falls_back(problem):
    from scripts.qwen4_decode.fast_decode import usable

    cfg = gen_config(temperature=0.7, top_k=20, top_p=0.95)
    ids = np.arange(32, dtype=np.int32)
    scores = np.arange(32, 0, -1, dtype=np.float16)
    assert usable(scores, ids, cfg, 100)
    if problem == "nan":
        scores[5] = np.nan
    if problem == "out_of_order":
        scores[10] = 35
    if problem == "tie":
        scores[1] = scores[0]
    if problem == "range":
        ids[10] = 100
    if problem == "float_ids":
        ids = ids.astype(float)
    if problem == "repeat":
        ids[1] = ids[0]
    if problem == "cutoff":
        scores /= 100
        scores[20] = scores[19]
        cfg.top_p = 0.999
    assert not usable(scores, ids, cfg, 100)


def test_compact_draw_maps_token_and_never_spends_an_extra_draw():
    from scripts.qwen4_decode.fast_decode import FastDecode

    outputs = {
        "short_ids": torch.arange(50, 82, dtype=torch.int32),
        "short_scores": torch.arange(32, 0, -1, dtype=torch.float16),
        "logits": torch.zeros(1, 1, 128, dtype=torch.float16),
    }
    session = SimpleNamespace(output=outputs.__getitem__)

    class Draw:
        def __init__(self):
            self.generated_ids = [13]

        def __call__(self, values, history):
            assert history is None and values.shape == (32,)
            self.generated_ids.append(2)
            return torch.tensor(2)

    draw = Draw()
    decode = SimpleNamespace(
        trial_sampler=draw,
        short=True,
        config=gen_config(temperature=0.7, top_k=20, top_p=0.95),
        model=SimpleNamespace(embedding_weight=torch.zeros(128, 1)),
        read_bytes=0,
        nshort=0,
        fallbacks=0,
    )
    assert FastDecode.scores(decode, session) == 52
    assert draw.generated_ids == [13, 52]
    outputs["short_scores"][1] = outputs["short_scores"][0]
    assert FastDecode.scores(decode, session) is outputs["logits"]
    assert (draw.generated_ids, decode.fallbacks, decode.nshort) == ([13, 52], 1, 1)


def test_alternating_rebinds_state_on_odd_and_even_requests(tmp_path, components):
    from scripts.qwen4_decode.fast_decode import FastDecode

    first, second = [session_for(components, "logits", True) for _ in range(2)]
    ple, _ = make_lookup(tmp_path, components[0])
    model = SimpleNamespace(
        profile="logits",
        decode_profiles={"logits": first},
        twins={first: second},
        ple=ple,
        embedding_weight=torch.zeros(16, 2048, dtype=torch.float16),
    )
    for prefix, steps in ((13, 5), (1, 4), (7, 1)):
        ple.reset()
        model.ple_conv_state = torch.full((1, 8192, 9), prefix, dtype=torch.float16)
        trial = FastDecode(model, gen_config(top_k=20, top_p=0.95, min_p=0), 0)
        for s in (first, second):
            s.model.history.clear()
            s.model.device.inputs["time_position_ids"] = torch.zeros(1, dtype=torch.int32)
            original = s.model.device

            def transfer(name, value, device=original):
                if name in device.inputs:
                    device.inputs[name].copy_(torch.from_numpy(value))
                else:
                    Device.set_input(device, name, value)

            original.set_input = transfer
        trial.begin()
        for step in range(steps):
            assert trial.step(7, 30 + step, 20 + step).argmax().item() == 7
        for n, s in enumerate((first, second)):
            assert s.model.history == [(prefix + i, 20 + i, 30 + i) for i in range(n, steps, 2)]


def test_shortlist_requires_one_token_decode():
    from tiiny_export.exporters.llm.qwen4_moe.craft.graph import Qwen4MoeGraph

    with pytest.raises(ValueError, match="Shortlist"):
        Qwen4MoeGraph(None, 64, 262144, None, shortlist=True)
