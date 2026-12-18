"""CPU unit tests for Qwen3.5 HybridStatePool and MTP speculative decoding."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.ports import PortMap
from tiiny_example.llm.common.generation import GenerationConfig
from tiiny_example.llm.qwen3_5.model import Qwen3_5Model
from tiiny_example.llm.qwen3_5.mtp import _SpeculativeSampler, _warped_probs
from tiiny_example.llm.qwen3_5.state import VERIFY_ROLLBACK_PORTS, HybridStatePool


class _MockDeviceTensor:
    """In-memory device tensor stand-in with identity tracking for overlap checks."""

    def __init__(self, name: str, shape: tuple[int, ...], dtype: str) -> None:
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.data = np.zeros(self.shape, dtype=np.dtype(dtype))

    def numpy(self) -> np.ndarray:
        return self.data.copy()


class _MockRuntimeModel:
    """Mock tiiny_runtime.Model enforcing disjoint input/output device buffers."""

    def __init__(
        self,
        input_specs: list[tuple[str, tuple[int, ...], str]],
        output_specs: list[tuple[str, tuple[int, ...], str]],
        *,
        prefix: str,
        dummy_inputs: set[str] | None = None,
        kernel: Callable[[dict[str, _MockDeviceTensor], dict[str, _MockDeviceTensor]], None] | None = None,
    ) -> None:
        self._input_names = [name for name, _, _ in input_specs]
        self._output_names = [name for name, _, _ in output_specs]
        self._input_infos = {
            name: SimpleNamespace(
                shape=shape,
                dtype=dtype,
                mem_size=int(np.prod(shape)) * np.dtype(dtype).itemsize,
                format=0,
            )
            for name, shape, dtype in input_specs
        }
        self._output_infos = {
            name: SimpleNamespace(
                shape=shape,
                dtype=dtype,
                mem_size=int(np.prod(shape)) * np.dtype(dtype).itemsize,
                format=0,
            )
            for name, shape, dtype in output_specs
        }
        dummies = dummy_inputs or set()
        self.dev_inputs: dict[str, _MockDeviceTensor | None] = {
            name: (None if name in dummies else _MockDeviceTensor(f"{prefix}:in:{name}", shape, dtype))
            for name, shape, dtype in input_specs
        }
        self.dev_outputs: dict[str, _MockDeviceTensor] = {
            name: _MockDeviceTensor(f"{prefix}:out:{name}", shape, dtype) for name, shape, dtype in output_specs
        }
        self._kernel = kernel
        self.run_count = 0
        self.closed = False

    def get_num_inputs(self) -> int:
        return len(self._input_names)

    def get_num_outputs(self) -> int:
        return len(self._output_names)

    def get_input_name(self, idx: int) -> str:
        return self._input_names[idx]

    def get_output_name(self, idx: int) -> str:
        return self._output_names[idx]

    def get_input_info(self, name: str) -> SimpleNamespace:
        return self._input_infos[name]

    def get_output_info(self, name: str) -> SimpleNamespace:
        return self._output_infos[name]

    def set_input(self, name: str, array: np.ndarray) -> None:
        buf = self.dev_inputs[name]
        if buf is None:
            raise RuntimeError(f"Unbound dummy input {name}")
        buf.data[...] = array

    def zero_input(self, name: str) -> None:
        buf = self.dev_inputs[name]
        if buf is None:
            raise RuntimeError(f"Unbound dummy input {name}")
        buf.data.fill(0)

    def get_dev_input(self, name: str) -> _MockDeviceTensor | None:
        return self.dev_inputs[name]

    def set_dev_input(self, name: str, buf: _MockDeviceTensor) -> None:
        self.dev_inputs[name] = buf

    def get_dev_output(self, name: str) -> _MockDeviceTensor:
        return self.dev_outputs[name]

    def set_dev_output(self, name: str, buf: _MockDeviceTensor) -> None:
        self.dev_outputs[name] = buf

    def get_output(self, name: str) -> _MockDeviceTensor:
        return self.dev_outputs[name]

    def run(self) -> None:
        if self.closed:
            raise RuntimeError("Model is closed")
        in_bufs = self.dev_inputs.values()
        if any(buf is None for buf in in_bufs):
            missing = [k for k, v in self.dev_inputs.items() if v is None]
            raise RuntimeError(f"Unbound dummy inputs at run(): {missing}")
        in_ids = {id(buf) for buf in in_bufs}
        out_ids = [id(buf) for buf in self.dev_outputs.values()]
        if len(set(out_ids)) != len(out_ids):
            raise AssertionError("Duplicate device buffer among graph outputs")
        overlap = in_ids.intersection(out_ids)
        if overlap:
            raise AssertionError("Device buffer overlap between graph inputs and outputs")
        self.run_count += 1
        if self._kernel is not None:
            self._kernel(self.dev_inputs, self.dev_outputs)

    def sync(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _RecordingCraftSession(CraftSession):
    """CraftSession that records every run_named call for test assertions."""

    def __init__(self, model: _MockRuntimeModel, port_map: PortMap) -> None:
        super().__init__(model, port_map)
        self.calls: list[tuple[dict[str, torch.Tensor], tuple[str, ...] | None]] = []

    def run_named(self, inputs, *, outputs=None):
        snapshot = {k: v.clone() for k, v in inputs.items()}
        self.calls.append((snapshot, tuple(outputs) if outputs is not None else None))
        return super().run_named(inputs, outputs=outputs)


def _rollback_shapes(
    *,
    num_linear_layers: int,
    verify_length: int,
    hidden_size: int,
) -> dict[str, tuple[int, ...]]:
    return {
        "gdn_conv": (num_linear_layers, hidden_size, 4 + verify_length),
        "gdn_kw": (num_linear_layers, 1, 2 * verify_length, hidden_size),
        "gdn_da": (num_linear_layers, 1, verify_length, verify_length + 1),
    }


def _target_port_specs(
    *,
    seq_len: int,
    hidden_size: int,
    vocab_size: int,
    linear_layers: tuple[int, ...],
    mode: str,
) -> tuple[PortMap, list[tuple[str, tuple[int, ...], str]], list[tuple[str, tuple[int, ...], str]]]:
    graph_inputs = [
        ("hidden", {"shape": [1, seq_len, hidden_size], "dtype": "float16"}),
        ("time_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("height_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("width_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("valid", {"shape": [1], "dtype": "int32"}),
        ("current", {"shape": [1], "dtype": "int32"}),
        ("linear_mask", {"shape": [1, seq_len], "dtype": "float16"}),
    ]
    input_specs: list[tuple[str, tuple[int, ...], str]] = [
        ("in_hidden", (1, seq_len, hidden_size), "float16"),
        ("in_tpos", (seq_len,), "int32"),
        ("in_hpos", (seq_len,), "int32"),
        ("in_wpos", (seq_len,), "int32"),
        ("in_valid", (1,), "int32"),
        ("in_current", (1,), "int32"),
        ("in_mask", (1, seq_len), "float16"),
    ]
    stages = []
    for layer_idx in linear_layers:
        conv_phys = f"cache_conv_{layer_idx}"
        state_phys = f"cache_state_{layer_idx}"
        input_specs.append((conv_phys, (1, hidden_size), "float16"))
        input_specs.append((state_phys, (1, hidden_size), "float16"))
        stages.append({"capacity": 1, "layer_ports": [("conv", {}), ("state", {})]})
    # One full-attention layer with KV cache ports.
    input_specs.append(("cache_key_full", (1, 16, hidden_size), "float16"))
    input_specs.append(("cache_val_full", (1, 16, hidden_size), "float16"))
    stages.append({"capacity": 1, "layer_ports": [("key", {}), ("value", {})]})

    logits_len = seq_len if mode == "verify" else 1
    graph_results = ["logits", "hidden_states"]
    output_specs: list[tuple[str, tuple[int, ...], str]] = [
        ("out_logits", (1, logits_len, vocab_size), "float16"),
        ("out_hidden", (1, seq_len, hidden_size), "float16"),
    ]
    if mode == "prefill":
        for layer_idx in linear_layers:
            graph_results.append(f"conv_{layer_idx}")
            output_specs.append((f"out_conv_{layer_idx}", (1, hidden_size), "float16"))
    elif mode == "decode":
        for layer_idx in linear_layers:
            graph_results.append(f"conv_{layer_idx}")
            output_specs.append((f"out_conv_{layer_idx}", (1, hidden_size), "float16"))
        for layer_idx in linear_layers:
            graph_results.append(f"state_{layer_idx}")
            output_specs.append((f"out_state_{layer_idx}", (1, hidden_size), "float16"))
    elif mode == "verify":
        rb_shapes = _rollback_shapes(
            num_linear_layers=len(linear_layers),
            verify_length=seq_len,
            hidden_size=hidden_size,
        )
        for name in VERIFY_ROLLBACK_PORTS:
            graph_results.append(name)
            output_specs.append((f"out_{name}", rb_shapes[name], "float16"))
    else:
        raise ValueError(mode)

    metadata = {
        "inputs": [name for name, _, _ in input_specs],
        "outputs": [name for name, _, _ in output_specs],
        "graph_inputs": graph_inputs,
        "graph_results": graph_results,
        "stages": stages,
    }
    return PortMap(metadata), input_specs, output_specs


def _gdn_commit_port_specs(
    *,
    verify_length: int,
    hidden_size: int,
    linear_layers: tuple[int, ...],
) -> tuple[PortMap, list[tuple[str, tuple[int, ...], str]], list[tuple[str, tuple[int, ...], str]]]:
    rb_shapes = _rollback_shapes(
        num_linear_layers=len(linear_layers),
        verify_length=verify_length,
        hidden_size=hidden_size,
    )
    graph_inputs = [
        ("step_onehot", {"shape": [1, 1, verify_length, 1], "dtype": "float16"}),
        ("gdn_conv", {"shape": list(rb_shapes["gdn_conv"]), "dtype": "float16"}),
        ("gdn_kw", {"shape": list(rb_shapes["gdn_kw"]), "dtype": "float16"}),
        ("gdn_da", {"shape": list(rb_shapes["gdn_da"]), "dtype": "float16"}),
    ]
    input_specs: list[tuple[str, tuple[int, ...], str]] = [
        ("in_step_onehot", (1, 1, verify_length, 1), "float16"),
        ("in_gdn_conv", rb_shapes["gdn_conv"], "float16"),
        ("in_gdn_kw", rb_shapes["gdn_kw"], "float16"),
        ("in_gdn_da", rb_shapes["gdn_da"], "float16"),
    ]
    stages = []
    for layer_idx in linear_layers:
        input_specs.append((f"commit_conv_{layer_idx}", (1, hidden_size), "float16"))
        input_specs.append((f"commit_state_{layer_idx}", (1, hidden_size), "float16"))
        stages.append({"capacity": 1, "layer_ports": [("conv", {}), ("state", {})]})

    graph_results: list[str] = []
    output_specs: list[tuple[str, tuple[int, ...], str]] = []
    for layer_idx in linear_layers:
        graph_results.append(f"conv_{layer_idx}")
        output_specs.append((f"out_conv_{layer_idx}", (1, hidden_size), "float16"))
    for layer_idx in linear_layers:
        graph_results.append(f"state_{layer_idx}")
        output_specs.append((f"out_state_{layer_idx}", (1, hidden_size), "float16"))

    metadata = {
        "inputs": [name for name, _, _ in input_specs],
        "outputs": [name for name, _, _ in output_specs],
        "graph_inputs": graph_inputs,
        "graph_results": graph_results,
        "stages": stages,
    }
    return PortMap(metadata), input_specs, output_specs


def _mtp_port_specs(
    *,
    seq_len: int,
    hidden_size: int,
    vocab_size: int,
    with_logits: bool,
) -> tuple[PortMap, list[tuple[str, tuple[int, ...], str]], list[tuple[str, tuple[int, ...], str]]]:
    graph_inputs = [
        ("next_token_embedding", {"shape": [1, seq_len, hidden_size], "dtype": "float16"}),
        ("target_hidden", {"shape": [1, seq_len, hidden_size], "dtype": "float16"}),
        ("time_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("height_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("width_position_ids", {"shape": [seq_len], "dtype": "int32"}),
        ("valid", {"shape": [1], "dtype": "int32"}),
        ("current", {"shape": [1], "dtype": "int32"}),
    ]
    input_specs: list[tuple[str, tuple[int, ...], str]] = [
        ("in_next_emb", (1, seq_len, hidden_size), "float16"),
        ("in_target_h", (1, seq_len, hidden_size), "float16"),
        ("in_tpos", (seq_len,), "int32"),
        ("in_hpos", (seq_len,), "int32"),
        ("in_wpos", (seq_len,), "int32"),
        ("in_valid", (1,), "int32"),
        ("in_current", (1,), "int32"),
        ("mtp_key", (1, 16, hidden_size), "float16"),
        ("mtp_val", (1, 16, hidden_size), "float16"),
    ]
    graph_results = ["logits", "mtp_hidden_states"] if with_logits else ["mtp_hidden_states"]
    output_specs: list[tuple[str, tuple[int, ...], str]] = (
        [("out_logits", (1, 1, vocab_size), "float16"), ("out_mtp_h", (1, 1, hidden_size), "float16")]
        if with_logits
        else [("out_mtp_h", (1, 1, hidden_size), "float16")]
    )
    metadata = {
        "inputs": [name for name, _, _ in input_specs],
        "outputs": [name for name, _, _ in output_specs],
        "graph_inputs": graph_inputs,
        "graph_results": graph_results,
        "capacity": 1,
        "layer_ports": [("key", {}), ("value", {})],
    }
    return PortMap(metadata), input_specs, output_specs


def _make_stateful_mtp_model(
    *,
    vocab_size: int = 12,
    hidden_size: int = 4,
    context_length: int = 32,
    prefill_length: int = 4,
    mtp_prefill_length: int = 4,
    num_draft_tokens: int = 4,
    linear_layers: tuple[int, ...] = (0, 1, 3),
    eos_ids: set[int] | None = None,
    target_logits_fn: Callable[[int, float, int], np.ndarray] | None = None,
    draft_logits_fn: Callable[[int, float, int], np.ndarray] | None = None,
) -> Qwen3_5Model:
    """Build a Qwen3_5Model backed by deterministic stateful mock CraftSessions.

    The target model updates ``conv`` and ``state`` step-by-step from the input embedding
    and position. ``verify`` packs per-step rollback summaries into ``gdn_conv``/``gdn_kw``/
    ``gdn_da`` without mutating caches, and ``gdn_commit`` commits the selected step via
    ``step_onehot``, so any rollback or aliasing bug fails immediately.
    """
    verify_length = num_draft_tokens + 1
    # Token t has embedding [t + 1, 0.5 * (t + 1), 0, 0], so token_id is uniquely recoverable.
    emb_table = torch.zeros(vocab_size, hidden_size, dtype=torch.float16)
    for tok in range(vocab_size):
        emb_table[tok, 0] = float(tok + 1)
        emb_table[tok, 1] = float(tok + 1) * 0.5

    def _default_target_logits(step_idx: int, state_val: float, pos: int) -> np.ndarray:
        scores = np.full(vocab_size, -4.0, dtype=np.float16)
        next_tok = (int(round(state_val)) + pos + 1) % (vocab_size - 1)
        scores[next_tok] = 6.0
        return scores

    t_logits_fn = target_logits_fn or _default_target_logits
    d_logits_fn = draft_logits_fn or t_logits_fn

    def _target_step(
        emb: np.ndarray,
        pos: int,
        conv_vals: dict[int, np.ndarray],
        state_vals: dict[int, np.ndarray],
        valid_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        for layer_idx in linear_layers:
            conv_vals[layer_idx] = (conv_vals[layer_idx] + emb * (layer_idx + 1) * 0.25).astype(np.float16)
            state_vals[layer_idx] = (state_vals[layer_idx] + conv_vals[layer_idx] * 0.5).astype(np.float16)
        # Hidden state encodes exact cumulative state + position so MTP receives true target hidden.
        h = np.zeros((hidden_size,), dtype=np.float16)
        h[0] = state_vals[linear_layers[0]][0, 0]
        h[1] = np.float16(pos)
        h[2] = emb[0]
        h[3] = np.float16(valid_pos)
        logits = t_logits_fn(valid_pos, float(state_vals[linear_layers[0]][0, 0]), pos)
        return h, logits

    def prefill_kernel(ins: dict[str, _MockDeviceTensor], outs: dict[str, _MockDeviceTensor]) -> None:
        cur = int(ins["in_current"].data[0])
        valid = int(ins["in_valid"].data[0])
        conv_vals = {idx: ins[f"cache_conv_{idx}"].data.copy() for idx in linear_layers}
        state_vals = {idx: ins[f"cache_state_{idx}"].data.copy() for idx in linear_layers}
        outs["out_hidden"].data.fill(0)
        last_logits = np.zeros((vocab_size,), dtype=np.float16)
        for i in range(cur):
            assert ins["in_mask"].data[0, i] == 1.0
            pos = int(ins["in_tpos"].data[i])
            h, last_logits = _target_step(ins["in_hidden"].data[0, i], pos, conv_vals, state_vals, valid + i)
            outs["out_hidden"].data[0, i] = h
        for i in range(cur, prefill_length):
            assert ins["in_mask"].data[0, i] == 0.0
        outs["out_logits"].data[0, 0] = last_logits
        # Prefill rotates conv via output ports and updates state in-place on its input buffer.
        for idx in linear_layers:
            outs[f"out_conv_{idx}"].data[...] = conv_vals[idx]
            ins[f"cache_state_{idx}"].data[...] = state_vals[idx]

    def verify_kernel(ins: dict[str, _MockDeviceTensor], outs: dict[str, _MockDeviceTensor]) -> None:
        cur = int(ins["in_current"].data[0])
        valid = int(ins["in_valid"].data[0])
        conv_vals = {idx: ins[f"cache_conv_{idx}"].data.copy() for idx in linear_layers}
        state_vals = {idx: ins[f"cache_state_{idx}"].data.copy() for idx in linear_layers}
        outs["out_hidden"].data.fill(0)
        outs["out_logits"].data.fill(0)
        outs["out_gdn_conv"].data.fill(0)
        outs["out_gdn_kw"].data.fill(0)
        outs["out_gdn_da"].data.fill(0)
        for step in range(verify_length):
            if step < cur:
                assert ins["in_mask"].data[0, step] == 1.0
                pos = int(ins["in_tpos"].data[step])
                h, step_logits = _target_step(ins["in_hidden"].data[0, step], pos, conv_vals, state_vals, valid + step)
                outs["out_hidden"].data[0, step] = h
                outs["out_logits"].data[0, step] = step_logits
            else:
                assert ins["in_mask"].data[0, step] == 0.0
            # Pack per-step conv/state into the 3 rollback tensors without mutating verify's input caches.
            for occ, idx in enumerate(linear_layers):
                outs["out_gdn_conv"].data[occ, :, step] = conv_vals[idx][0]
                outs["out_gdn_kw"].data[occ, 0, step, :] = state_vals[idx][0]
                outs["out_gdn_da"].data[occ, 0, step, step] = np.float16(1.0)

    def gdn_commit_kernel(ins: dict[str, _MockDeviceTensor], outs: dict[str, _MockDeviceTensor]) -> None:
        onehot = ins["in_step_onehot"].data.reshape(-1)
        assert onehot.shape == (verify_length,)
        assert np.count_nonzero(onehot == 1.0) == 1 and float(onehot.sum()) == 1.0
        step_idx = int(np.argmax(onehot))
        for occ, idx in enumerate(linear_layers):
            # Read active input cache to validate it is readable, then commit the chosen step.
            _ = ins[f"commit_conv_{idx}"].data
            _ = ins[f"commit_state_{idx}"].data
            assert ins["in_gdn_da"].data[occ, 0, step_idx, step_idx] == 1.0
            outs[f"out_conv_{idx}"].data[0] = ins["in_gdn_conv"].data[occ, :, step_idx]
            outs[f"out_state_{idx}"].data[0] = ins["in_gdn_kw"].data[occ, 0, step_idx, :]

    def decode_kernel(ins: dict[str, _MockDeviceTensor], outs: dict[str, _MockDeviceTensor]) -> None:
        assert int(ins["in_current"].data[0]) == 1
        assert ins["in_mask"].data[0, 0] == 1.0
        valid = int(ins["in_valid"].data[0])
        pos = int(ins["in_tpos"].data[0])
        conv_vals = {idx: ins[f"cache_conv_{idx}"].data.copy() for idx in linear_layers}
        state_vals = {idx: ins[f"cache_state_{idx}"].data.copy() for idx in linear_layers}
        h, step_logits = _target_step(ins["in_hidden"].data[0, 0], pos, conv_vals, state_vals, valid)
        outs["out_hidden"].data[0, 0] = h
        outs["out_logits"].data[0, 0] = step_logits
        for idx in linear_layers:
            outs[f"out_conv_{idx}"].data[...] = conv_vals[idx]
            outs[f"out_state_{idx}"].data[...] = state_vals[idx]

    def mtp_kv_kernel(with_logits: bool):
        def _run(ins: dict[str, _MockDeviceTensor], outs: dict[str, _MockDeviceTensor]) -> None:
            cur = int(ins["in_current"].data[0])
            valid = int(ins["in_valid"].data[0])
            last_h = np.zeros((hidden_size,), dtype=np.float16)
            last_logits = np.zeros((vocab_size,), dtype=np.float16)
            for i in range(cur):
                slot = valid + i
                emb = ins["in_next_emb"].data[0, i]
                prev_h = ins["in_target_h"].data[0, i]
                pos = int(ins["in_tpos"].data[i])
                if slot < ins["mtp_key"].data.shape[1]:
                    ins["mtp_key"].data[0, slot] = prev_h
                    ins["mtp_val"].data[0, slot] = emb
                next_state = float(prev_h[0]) + float(emb[0]) * 0.25 * 0.5
                last_h = np.array([next_state, float(pos), float(emb[0]), float(slot + 1)], dtype=np.float16)
                if with_logits:
                    last_logits = d_logits_fn(slot + 1, next_state, pos)
            outs["out_mtp_h"].data[0, 0] = last_h
            if with_logits:
                outs["out_logits"].data[0, 0] = last_logits

        return _run

    pf_pm, pf_in, pf_out = _target_port_specs(
        seq_len=prefill_length,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        linear_layers=linear_layers,
        mode="prefill",
    )
    vf_pm, vf_in, vf_out = _target_port_specs(
        seq_len=verify_length,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        linear_layers=linear_layers,
        mode="verify",
    )
    gc_pm, gc_in, gc_out = _gdn_commit_port_specs(
        verify_length=verify_length,
        hidden_size=hidden_size,
        linear_layers=linear_layers,
    )
    de_pm, de_in, de_out = _target_port_specs(
        seq_len=1,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        linear_layers=linear_layers,
        mode="decode",
    )
    mp_pm, mp_in, mp_out = _mtp_port_specs(
        seq_len=mtp_prefill_length, hidden_size=hidden_size, vocab_size=vocab_size, with_logits=False
    )
    mc_pm, mc_in, mc_out = _mtp_port_specs(
        seq_len=num_draft_tokens, hidden_size=hidden_size, vocab_size=vocab_size, with_logits=False
    )
    md_pm, md_in, md_out = _mtp_port_specs(seq_len=1, hidden_size=hidden_size, vocab_size=vocab_size, with_logits=True)

    prefill = _RecordingCraftSession(_MockRuntimeModel(pf_in, pf_out, prefix="prefill", kernel=prefill_kernel), pf_pm)
    verify = _RecordingCraftSession(
        _MockRuntimeModel(
            vf_in,
            vf_out,
            prefix="verify",
            dummy_inputs={phys for _, phys, _ in vf_pm.cache_ports},
            kernel=verify_kernel,
        ),
        vf_pm,
    )
    gdn_commit = _RecordingCraftSession(
        _MockRuntimeModel(
            gc_in,
            gc_out,
            prefix="gdn_commit",
            dummy_inputs={phys for _, phys, _ in gc_pm.cache_ports}
            | {gc_pm.resolve_input(n) for n in VERIFY_ROLLBACK_PORTS},
            kernel=gdn_commit_kernel,
        ),
        gc_pm,
    )
    decode = _RecordingCraftSession(
        _MockRuntimeModel(
            de_in,
            de_out,
            prefix="decode",
            dummy_inputs={phys for _, phys, _ in de_pm.cache_ports},
            kernel=decode_kernel,
        ),
        de_pm,
    )
    mtp_prefill = _RecordingCraftSession(
        _MockRuntimeModel(mp_in, mp_out, prefix="mtp_prefill", kernel=mtp_kv_kernel(False)), mp_pm
    )
    mtp_catchup = _RecordingCraftSession(
        _MockRuntimeModel(
            mc_in,
            mc_out,
            prefix="mtp_catchup",
            dummy_inputs={phys for _, phys, _ in mc_pm.cache_ports},
            kernel=mtp_kv_kernel(False),
        ),
        mc_pm,
    )
    mtp_decode = _RecordingCraftSession(
        _MockRuntimeModel(
            md_in,
            md_out,
            prefix="mtp_decode",
            dummy_inputs={phys for _, phys, _ in md_pm.cache_ports},
            kernel=mtp_kv_kernel(True),
        ),
        md_pm,
    )

    state_pool = HybridStatePool(prefill, verify, gdn_commit, decode, verify_length)
    mtp_prefill.bind_shared_caches(mtp_catchup)
    mtp_prefill.bind_shared_caches(mtp_decode)

    model = Qwen3_5Model.__new__(Qwen3_5Model)
    model.config = {}
    model.context_length = context_length
    model.prefill = prefill
    model.verify = verify
    model.gdn_commit = gdn_commit
    model.decode = decode
    model.mtp_prefill = mtp_prefill
    model.mtp_catchup = mtp_catchup
    model.mtp_decode = mtp_decode
    model.state_pool = state_pool
    model.prefill_length = prefill_length
    model.mtp_prefill_length = mtp_prefill_length
    model.num_draft_tokens = num_draft_tokens
    model.verify_length = verify_length
    model.embedding_weight = emb_table
    model.eos_ids = {vocab_size - 1} if eos_ids is None else set(eos_ids)
    model.preprocess_prompt = lambda _: torch.tensor([[1, 2, 3]], dtype=torch.long)
    model.tokenizer = MagicMock()
    model.tokenizer.decode.side_effect = lambda ids, **kwargs: str(ids)
    model.dynamic_vision_session = None
    model.dynamic_vision_config = None
    model.processor = None
    return model


class HybridStatePoolTests(unittest.TestCase):
    def test_port_validation_and_zero_copy_rollback_binding(self) -> None:
        layers = (0, 2, 10)
        pf_pm, pf_in, pf_out = _target_port_specs(
            seq_len=2, hidden_size=2, vocab_size=4, linear_layers=layers, mode="prefill"
        )
        vf_pm, vf_in, vf_out = _target_port_specs(
            seq_len=3, hidden_size=2, vocab_size=4, linear_layers=layers, mode="verify"
        )
        gc_pm, gc_in, gc_out = _gdn_commit_port_specs(verify_length=3, hidden_size=2, linear_layers=layers)
        de_pm, de_in, de_out = _target_port_specs(
            seq_len=1, hidden_size=2, vocab_size=4, linear_layers=layers, mode="decode"
        )
        # Verify does not auto-rotate any recurrent cache; gdn_commit auto-rotates all 6.
        self.assertEqual(vf_pm.state_output_pairs, ())
        self.assertEqual(len(gc_pm.state_output_pairs), 6)

        prefill = CraftSession(_MockRuntimeModel(pf_in, pf_out, prefix="pf"), pf_pm)
        verify = CraftSession(
            _MockRuntimeModel(vf_in, vf_out, prefix="vf", dummy_inputs={p for _, p, _ in vf_pm.cache_ports}), vf_pm
        )
        gdn_commit = CraftSession(
            _MockRuntimeModel(
                gc_in,
                gc_out,
                prefix="gc",
                dummy_inputs={p for _, p, _ in gc_pm.cache_ports}
                | {gc_pm.resolve_input(n) for n in VERIFY_ROLLBACK_PORTS},
            ),
            gc_pm,
        )
        decode = CraftSession(
            _MockRuntimeModel(de_in, de_out, prefix="de", dummy_inputs={p for _, p, _ in de_pm.cache_ports}), de_pm
        )

        pool = HybridStatePool(prefill, verify, gdn_commit, decode, verify_length=3)
        self.assertEqual(pool.num_slots, 6)
        conv_slots = [s for s in pool._slots if s.role == "conv"]
        self.assertEqual([s.prefill_in for s in conv_slots], ["cache_conv_0", "cache_conv_2", "cache_conv_10"])
        self.assertEqual([s.commit_in for s in conv_slots], ["commit_conv_0", "commit_conv_2", "commit_conv_10"])
        for name in VERIFY_ROLLBACK_PORTS:
            self.assertIs(
                gdn_commit.model.get_dev_input(gc_pm.resolve_input(name)),
                verify.model.get_dev_output(vf_pm.resolve_output(name)),
            )

        with self.assertRaises(ValueError):
            pool.commit_verify(-1)
        with self.assertRaises(ValueError):
            pool.commit_verify(3)

        # Incompatible rollback buffer layout must fail fast.
        bad_gc_in = [(n, (3, 2, 99) if n == "in_gdn_conv" else shape, dtype) for n, shape, dtype in gc_in]
        bad_commit = CraftSession(
            _MockRuntimeModel(
                bad_gc_in,
                gc_out,
                prefix="bgc",
                dummy_inputs={p for _, p, _ in gc_pm.cache_ports}
                | {gc_pm.resolve_input(n) for n in VERIFY_ROLLBACK_PORTS},
            ),
            gc_pm,
        )
        with self.assertRaisesRegex(ValueError, "Incompatible rollback buffer layout"):
            HybridStatePool(prefill, verify, bad_commit, decode, verify_length=3)

        # Wrong step_onehot length must fail fast.
        with self.assertRaisesRegex(ValueError, "step_onehot shape"):
            HybridStatePool(prefill, verify, gdn_commit, decode, verify_length=5)

    def test_pointer_rotation_disjointness_across_cycles_and_reset(self) -> None:
        model = _make_stateful_mtp_model(prefill_length=2, num_draft_tokens=4)
        pool = model.state_pool
        assert pool is not None

        def _assert_all_disjoint() -> None:
            for slot in pool._slots:
                p_in = model.prefill.model.get_dev_input(slot.prefill_in)
                v_in = model.verify.model.get_dev_input(slot.verify_in)
                c_in = model.gdn_commit.model.get_dev_input(slot.commit_in)
                d_in = model.decode.model.get_dev_input(slot.decode_in)
                self.assertIs(p_in, v_in)
                self.assertIs(p_in, c_in)
                self.assertIs(p_in, d_in)
                bufs = [p_in, model.gdn_commit.model.get_dev_output(model.gdn_commit._state_pairs[slot.commit_in])]
                if slot.prefill_in in model.prefill._state_pairs:
                    bufs.append(model.prefill.model.get_dev_output(model.prefill._state_pairs[slot.prefill_in]))
                if slot.decode_in in model.decode._state_pairs:
                    bufs.append(model.decode.model.get_dev_output(model.decode._state_pairs[slot.decode_in]))
                self.assertEqual(len({id(b) for b in bufs}), len(bufs))
            for name in VERIFY_ROLLBACK_PORTS:
                self.assertIs(
                    model.gdn_commit.model.get_dev_input(model.gdn_commit.port_map.resolve_input(name)),
                    model.verify.model.get_dev_output(model.verify.port_map.resolve_output(name)),
                )

        initial_pf_in = {s.prefill_in: model.prefill.model.get_dev_input(s.prefill_in) for s in pool._slots}
        initial_gc_out = {out: model.gdn_commit.model.get_dev_output(out) for out in model.gdn_commit._initial_outputs}

        for cycle in range(3):
            pool.reset()
            _assert_all_disjoint()
            for slot in pool._slots:
                self.assertIs(model.prefill.model.get_dev_input(slot.prefill_in), initial_pf_in[slot.prefill_in])
                self.assertTrue(np.all(model.prefill.model.get_dev_input(slot.prefill_in).data == 0))
            for out, buf in initial_gc_out.items():
                self.assertIs(model.gdn_commit.model.get_dev_output(out), buf)

            # Prefill rotates conv and propagates to verify, gdn_commit, and decode.
            model.prefill.run_named(
                {
                    "hidden": torch.ones(1, 2, 4).half(),
                    "time_position_ids": torch.tensor([0, 1], dtype=torch.int32),
                    "height_position_ids": torch.tensor([0, 1], dtype=torch.int32),
                    "width_position_ids": torch.tensor([0, 1], dtype=torch.int32),
                    "valid": torch.tensor([0], dtype=torch.int32),
                    "current": torch.tensor([2], dtype=torch.int32),
                    "linear_mask": torch.ones(1, 2).half(),
                },
                outputs=("logits", "hidden_states"),
            )
            _assert_all_disjoint()

            # Repeated verify + gdn_commit calls across every accepted step index.
            for step_idx in (0, 4, 2, 1, 3):
                model.verify.run_named(
                    {
                        "hidden": torch.ones(1, 5, 4).half(),
                        "time_position_ids": torch.arange(5, dtype=torch.int32),
                        "height_position_ids": torch.arange(5, dtype=torch.int32),
                        "width_position_ids": torch.arange(5, dtype=torch.int32),
                        "valid": torch.tensor([2], dtype=torch.int32),
                        "current": torch.tensor([5], dtype=torch.int32),
                        "linear_mask": torch.ones(1, 5).half(),
                    },
                    outputs=("logits", "hidden_states"),
                )
                commit_out_before = {
                    s.commit_in: model.gdn_commit.model.get_dev_output(model.gdn_commit._state_pairs[s.commit_in])
                    for s in pool._slots
                }
                old_in_before = {s.commit_in: model.gdn_commit.model.get_dev_input(s.commit_in) for s in pool._slots}
                pool.commit_verify(step_idx)
                last_call_in, last_call_out = model.gdn_commit.calls[-1]
                self.assertEqual(last_call_out, ())
                self.assertEqual(tuple(last_call_in["step_onehot"].shape), (1, 1, 5, 1))
                self.assertEqual(int(last_call_in["step_onehot"].reshape(-1).argmax().item()), step_idx)
                for s in pool._slots:
                    self.assertIs(model.gdn_commit.model.get_dev_input(s.commit_in), commit_out_before[s.commit_in])
                    self.assertIs(
                        model.gdn_commit.model.get_dev_output(model.gdn_commit._state_pairs[s.commit_in]),
                        old_in_before[s.commit_in],
                    )
                _assert_all_disjoint()

            # Single-token decode rotation synced back to prefill, verify, and gdn_commit.
            for _ in range(2 + cycle):
                model.decode.run_named(
                    {
                        "hidden": torch.ones(1, 1, 4).half(),
                        "time_position_ids": torch.tensor([7], dtype=torch.int32),
                        "height_position_ids": torch.tensor([7], dtype=torch.int32),
                        "width_position_ids": torch.tensor([7], dtype=torch.int32),
                        "valid": torch.tensor([7], dtype=torch.int32),
                        "current": torch.tensor([1], dtype=torch.int32),
                        "linear_mask": torch.ones(1, 1).half(),
                    },
                    outputs=("logits", "hidden_states"),
                )
                pool.sync_from_decode()
                _assert_all_disjoint()

        # close() restores original buffer ownership before session close.
        pool.close()
        for name, buf in initial_pf_in.items():
            self.assertIs(model.prefill.model.get_dev_input(name), buf)
        for out, buf in initial_gc_out.items():
            self.assertIs(model.gdn_commit.model.get_dev_output(out), buf)


class Qwen35MTPGenerationTests(unittest.TestCase):
    def test_prefill_shifted_pairs_and_cross_chunk_boundary(self) -> None:
        model = _make_stateful_mtp_model(
            prefill_length=4,
            mtp_prefill_length=3,
            num_draft_tokens=4,
            context_length=32,
        )
        # 7-token prompt -> 2 target prefill chunks (4 + 3) -> 6 shifted pairs -> 2 mtp_prefill calls (3 + 3).
        model.preprocess_prompt = lambda _: torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
        _, stats = model.generate("prompt", max_new_tokens=1, use_mtp=True)
        self.assertEqual(stats["generated_tokens"], 1)
        self.assertEqual(stats["verify_steps"], 0)
        self.assertEqual(stats["decode_steps"], 0)
        self.assertEqual(stats["decode_tps"], 0.0)
        self.assertEqual(len(model.prefill.calls), 2)
        self.assertEqual(len(model.mtp_prefill.calls), 2)
        self.assertEqual(len(model.verify.calls), 0)
        self.assertEqual(len(model.gdn_commit.calls), 0)
        self.assertEqual(len(model.decode.calls), 0)
        self.assertEqual(len(model.mtp_decode.calls), 0)
        self.assertEqual(len(model.mtp_catchup.calls), 0)

        call0_in, call0_out = model.mtp_prefill.calls[0]
        call1_in, call1_out = model.mtp_prefill.calls[1]
        self.assertEqual(call0_out, ())
        self.assertEqual(call1_out, ())
        self.assertEqual(call0_in["valid"].item(), 0)
        self.assertEqual(call0_in["current"].item(), 3)
        self.assertEqual(call0_in["time_position_ids"].tolist(), [1, 2, 3])
        self.assertEqual(call0_in["next_token_embedding"][0, :, 0].tolist(), [3.0, 4.0, 5.0])
        self.assertEqual(call1_in["valid"].item(), 3)
        self.assertEqual(call1_in["current"].item(), 3)
        self.assertEqual(call1_in["time_position_ids"].tolist(), [4, 5, 6])
        self.assertEqual(call1_in["next_token_embedding"][0, :, 0].tolist(), [6.0, 7.0, 8.0])
        self.assertEqual(call1_in["target_hidden"][0, :, 3].tolist(), [3.0, 4.0, 5.0])

    def test_single_token_prompt_skips_mtp_prefill(self) -> None:
        model = _make_stateful_mtp_model(prefill_length=4, num_draft_tokens=4)
        model.preprocess_prompt = lambda _: torch.tensor([[2]], dtype=torch.long)
        text_mtp, stats_mtp = model.generate("p", max_new_tokens=6, use_mtp=True)
        self.assertEqual(len(model.mtp_prefill.calls), 0)
        self.assertEqual(model.mtp_decode.calls[0][0]["valid"].item(), 0)
        text_ref, _ = model.generate("p", max_new_tokens=6, use_mtp=False)
        self.assertEqual(text_mtp, text_ref)
        self.assertEqual(stats_mtp["generated_tokens"], 6)

    def test_full_partial_and_zero_acceptance_match_autoregressive(self) -> None:
        target_seq = [4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8]

        def target_fn(valid_pos: int, state_val: float, pos: int) -> np.ndarray:
            scores = np.full(12, -5.0, dtype=np.float16)
            step = valid_pos - 2
            tok = target_seq[step % len(target_seq)]
            scores[tok] = 5.0 + float(state_val) * 0.01
            return scores

        cases = [
            ("full_accept_4", lambda step, _s, _p: target_seq[(step - 2) % len(target_seq)], 4, 4, True),
            (
                "partial_accept_2",
                lambda step, _s, _p: (
                    target_seq[(step - 2) % len(target_seq)]
                    if (step - 3) % 3 < 2
                    else (target_seq[(step - 2) % len(target_seq)] + 1) % 11
                ),
                2,
                4,
                True,
            ),
            (
                "zero_accept_0",
                lambda step, _s, _p: (target_seq[(step - 2) % len(target_seq)] + 1) % 11,
                0,
                4,
                False,
            ),
        ]

        for name, draft_tok_fn, expected_accept_first, expected_draft_first, expect_catchup in cases:
            with self.subTest(case=name):

                def draft_fn(valid_pos: int, state_val: float, pos: int, fn=draft_tok_fn) -> np.ndarray:
                    scores = np.full(12, -5.0, dtype=np.float16)
                    scores[fn(valid_pos, state_val, pos)] = 5.0
                    return scores

                model = _make_stateful_mtp_model(
                    target_logits_fn=target_fn,
                    draft_logits_fn=draft_fn,
                    num_draft_tokens=4,
                    context_length=32,
                )
                ref_text, _ = model.generate("p", max_new_tokens=11, use_mtp=False)
                model.verify.calls.clear()
                model.gdn_commit.calls.clear()
                model.mtp_catchup.calls.clear()
                model.mtp_decode.calls.clear()

                mtp_text, stats = model.generate("p", max_new_tokens=11, use_mtp=True)
                self.assertEqual(mtp_text, ref_text)
                self.assertEqual(stats["generated_tokens"], 11)
                self.assertGreater(stats["verify_steps"], 0)
                self.assertEqual(len(model.gdn_commit.calls), stats["verify_steps"])
                # Verify must NEVER download gdn_conv/gdn_kw/gdn_da to host; gdn_commit downloads nothing.
                for _, req_outputs in model.verify.calls:
                    self.assertEqual(req_outputs, ("logits", "hidden_states"))
                for _, commit_outputs in model.gdn_commit.calls:
                    self.assertEqual(commit_outputs, ())
                if not expect_catchup:
                    self.assertEqual(stats["accepted_drafts_total"], 0)
                    self.assertEqual(stats["acceptance_rate"], 0.0)
                    self.assertEqual(len(model.mtp_catchup.calls), 0)
                else:
                    self.assertGreater(len(model.mtp_catchup.calls), 0)
                    first_catchup = model.mtp_catchup.calls[0][0]
                    self.assertEqual(first_catchup["current"].item(), expected_accept_first)
                    self.assertEqual(first_catchup["valid"].item(), 3)
                if name == "full_accept_4":
                    self.assertEqual(stats["verify_steps"], 2)
                    self.assertEqual(stats["accepted_drafts_total"], 8)
                    self.assertEqual(stats["draft_tokens_total"], 8)
                    self.assertAlmostEqual(stats["acceptance_rate"], 1.0)
                    self.assertAlmostEqual(stats["avg_accepted_per_round"], 4.0)
                    self.assertEqual(len(model.mtp_catchup.calls), 1)
                elif name == "partial_accept_2":
                    self.assertEqual(expected_draft_first, 4)
                    self.assertGreater(stats["accepted_drafts_total"], 0)
                    self.assertLess(stats["acceptance_rate"], 1.0)

    def test_early_eos_in_draft_accepted_and_rejected(self) -> None:
        eos = 11
        seq_accept = {2: 4, 3: 5, 4: eos, 5: 7}

        def logits_from_map(mapping: dict[int, int]):
            def _fn(valid_pos: int, _state: float, _pos: int) -> np.ndarray:
                scores = np.full(12, -5.0, dtype=np.float16)
                scores[mapping.get(valid_pos, 1)] = 5.0
                return scores

            return _fn

        model_a = _make_stateful_mtp_model(
            eos_ids={eos},
            target_logits_fn=logits_from_map(seq_accept),
            draft_logits_fn=logits_from_map(seq_accept),
        )
        ref_a, _ = model_a.generate("p", max_new_tokens=10, use_mtp=False)
        model_a.verify.calls.clear()
        model_a.mtp_catchup.calls.clear()
        model_a.mtp_decode.calls.clear()
        mtp_a, stats_a = model_a.generate("p", max_new_tokens=10, use_mtp=True)
        self.assertEqual(mtp_a, "[4, 5]")
        self.assertEqual(mtp_a, ref_a)
        self.assertEqual(stats_a["generated_tokens"], 2)
        self.assertEqual(len(model_a.mtp_decode.calls), 2)
        self.assertEqual(model_a.verify.calls[0][0]["current"].item(), 3)
        torch.testing.assert_close(
            model_a.verify.calls[0][0]["linear_mask"],
            torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]).half(),
        )
        self.assertEqual(len(model_a.mtp_catchup.calls), 0)

        target_b = {2: 4, 3: 5, 4: 6, 5: 7, 6: eos}
        draft_b = {3: 5, 4: eos, 5: 7, 6: eos}
        model_b = _make_stateful_mtp_model(
            eos_ids={eos},
            target_logits_fn=logits_from_map(target_b),
            draft_logits_fn=logits_from_map(draft_b),
        )
        ref_b, _ = model_b.generate("p", max_new_tokens=10, use_mtp=False)
        mtp_b, stats_b = model_b.generate("p", max_new_tokens=10, use_mtp=True)
        self.assertEqual(mtp_b, "[4, 5, 6, 7]")
        self.assertEqual(mtp_b, ref_b)
        self.assertEqual(stats_b["generated_tokens"], 4)

    def test_eos_as_next_pending_stops_cleanly(self) -> None:
        eos = 11
        target_map = {2: 4, 3: 5, 4: 6, 5: eos}
        draft_map = {3: 5, 4: 6, 5: 8, 6: 9}

        def make_fn(m):
            def _fn(valid_pos: int, _s: float, _p: int) -> np.ndarray:
                scores = np.full(12, -5.0, dtype=np.float16)
                scores[m.get(valid_pos, 1)] = 5.0
                return scores

            return _fn

        model = _make_stateful_mtp_model(
            eos_ids={eos},
            target_logits_fn=make_fn(target_map),
            draft_logits_fn=make_fn(draft_map),
        )
        ref, _ = model.generate("p", max_new_tokens=10, use_mtp=False)
        model.mtp_catchup.calls.clear()
        mtp, stats = model.generate("p", max_new_tokens=10, use_mtp=True)
        self.assertEqual(mtp, "[4, 5, 6]")
        self.assertEqual(mtp, ref)
        self.assertEqual(stats["generated_tokens"], 3)
        self.assertEqual(len(model.mtp_catchup.calls), 0)

    def test_remaining_boundaries_and_context_edge_fallback(self) -> None:
        model = _make_stateful_mtp_model(context_length=12, num_draft_tokens=4)
        ref2, _ = model.generate("p", max_new_tokens=2, use_mtp=False)
        model.verify.calls.clear()
        model.decode.calls.clear()
        mtp2, stats2 = model.generate("p", max_new_tokens=2, use_mtp=True)
        self.assertEqual(mtp2, ref2)
        self.assertEqual(stats2["verify_steps"], 0)
        self.assertEqual(stats2["decode_steps"], 1)
        self.assertEqual(len(model.verify.calls), 0)
        self.assertEqual(len(model.decode.calls), 1)

        ref4, _ = model.generate("p", max_new_tokens=4, use_mtp=False)
        model.verify.calls.clear()
        mtp4, stats4 = model.generate("p", max_new_tokens=4, use_mtp=True)
        self.assertEqual(mtp4, ref4)
        self.assertEqual(model.verify.calls[0][0]["current"].item(), 3)
        self.assertEqual(stats4["generated_tokens"], 4)

        ref9, _ = model.generate("p", max_new_tokens=9, use_mtp=False)
        model.verify.calls.clear()
        model.decode.calls.clear()
        mtp9, stats9 = model.generate("p", max_new_tokens=9, use_mtp=True)
        self.assertEqual(mtp9, ref9)
        self.assertEqual(stats9["generated_tokens"], 9)
        self.assertGreater(len(model.verify.calls), 0)
        self.assertGreater(len(model.decode.calls), 0)

    def test_repeated_requests_and_no_mtp_mode_switching(self) -> None:
        model = _make_stateful_mtp_model(context_length=24, num_draft_tokens=4)
        outputs = []
        for use_mtp in (True, False, True, False, True):
            text, stats = model.generate("p", max_new_tokens=8, use_mtp=use_mtp)
            outputs.append(text)
            self.assertEqual(stats["generated_tokens"], 8)
            if use_mtp:
                self.assertIn("verify_steps", stats)
            else:
                self.assertNotIn("verify_steps", stats)
        self.assertEqual(len(set(outputs)), 1)

    def test_greedy_with_penalties_matches_autoregressive(self) -> None:
        base = np.array([2.0, 2.5, 2.3, 1.9, 2.4, 2.1, 1.8, 2.2, 1.7, 1.6, 1.5, -10.0], dtype=np.float16)

        def fixed_logits(_valid_pos: int, _state: float, _pos: int) -> np.ndarray:
            return base.copy()

        def shifted_draft(_valid_pos: int, _state: float, _pos: int) -> np.ndarray:
            d = base.copy()
            d[0] += 0.4
            return d

        model = _make_stateful_mtp_model(
            target_logits_fn=fixed_logits,
            draft_logits_fn=shifted_draft,
            context_length=24,
        )
        kwargs = {
            "max_new_tokens": 10,
            "temperature": 0.0,
            "repetition_penalty": 1.5,
            "presence_penalty": 0.4,
            "frequency_penalty": 0.3,
        }
        ref_text, _ = model.generate("p", **kwargs, use_mtp=False)
        mtp_text, _ = model.generate("p", **kwargs, use_mtp=True)
        self.assertEqual(mtp_text, ref_text)

    def test_stochastic_sampling_reproducibility_and_rejection_distribution(self) -> None:
        target_vec = np.array([1.2, 2.0, 0.5, 1.7, -0.5, 0.1, 0.2, 0.3, -1.0, 0.4, 0.0, -9.0], dtype=np.float16)
        draft_vec = np.array([2.4, 0.2, 1.8, 0.4, 1.0, -0.2, 0.0, 0.1, 0.2, -0.5, 0.3, -9.0], dtype=np.float16)

        model = _make_stateful_mtp_model(
            target_logits_fn=lambda _v, _s, _p: target_vec.copy(),
            draft_logits_fn=lambda _v, _s, _p: draft_vec.copy(),
            context_length=32,
        )
        kwargs = {
            "max_new_tokens": 12,
            "temperature": 0.8,
            "top_k": 5,
            "top_p": 0.9,
            "min_p": 0.05,
            "seed": 12345,
        }
        text1, stats1 = model.generate("p", **kwargs, use_mtp=True)
        text2, stats2 = model.generate("p", **kwargs, use_mtp=True)
        self.assertEqual(text1, text2)
        self.assertEqual(stats1["accepted_drafts_total"], stats2["accepted_drafts_total"])
        self.assertEqual(stats1["generated_tokens"], 12)

        gen = GenerationConfig(max_new_tokens=8, temperature=0.8, top_k=5, top_p=0.9, min_p=0.05, seed=7)
        sampler = _SpeculativeSampler(gen, prompt_ids=None)
        t_logits = torch.from_numpy(target_vec).float()
        d_logits = torch.from_numpy(draft_vec).float()
        p_ref = _warped_probs(t_logits, temperature=0.8, top_k=5, top_p=0.9, min_p=0.05)
        verify_logits = torch.stack([t_logits, t_logits], dim=0).unsqueeze(0)

        counts = torch.zeros_like(p_ref, dtype=torch.float64)
        trials = 12000
        for _ in range(trials):
            cand, q = sampler.sample_draft(d_logits, ())
            assert q is not None
            accepted, next_tok = sampler.verify(verify_logits, [cand], [q])
            emitted = cand if accepted == 1 else next_tok
            counts[emitted] += 1.0
        empirical = counts / trials
        self.assertLess(float((empirical - p_ref.double()).abs().max().item()), 0.015)

    def test_generate_images_mrope_positions_with_mtp(self) -> None:
        model = _make_stateful_mtp_model(prefill_length=4, mtp_prefill_length=4, context_length=32)
        positions = torch.tensor(
            [
                [[0, 1, 1, 1, 2]],
                [[0, 1, 1, 2, 2]],
                [[0, 1, 2, 1, 2]],
            ],
            dtype=torch.int32,
        )
        embeds = torch.nn.functional.embedding(
            torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long), model.embedding_weight
        )

        ref_text, _ = model.generate(
            inputs_embeds=embeds,
            position_ids=positions,
            max_new_tokens=7,
            use_mtp=False,
        )
        model.mtp_prefill.calls.clear()
        model.verify.calls.clear()
        mtp_text, stats = model.generate(
            inputs_embeds=embeds,
            position_ids=positions,
            max_new_tokens=7,
            use_mtp=True,
        )
        self.assertEqual(mtp_text, ref_text)
        self.assertEqual(stats["generated_tokens"], 7)
        mp0 = model.mtp_prefill.calls[0][0]
        self.assertEqual(mp0["time_position_ids"][:3].tolist(), [1, 1, 1])
        self.assertEqual(mp0["height_position_ids"][:3].tolist(), [1, 1, 2])
        self.assertEqual(mp0["width_position_ids"][:3].tolist(), [1, 2, 1])
        self.assertEqual(model.verify.calls[0][0]["time_position_ids"][0].item(), 3)
        self.assertEqual(model.verify.calls[0][0]["height_position_ids"][0].item(), 3)
        self.assertEqual(model.verify.calls[0][0]["width_position_ids"][0].item(), 3)

        model.config = {"image_token_id": 9, "spatial_merge_size": 2}
        model.model_dir = Path("/tmp")
        model.dynamic_vision_config = {"patch_capacity": 4}
        model.dynamic_vision_session = MagicMock()
        model.processor = MagicMock()
        fake_item = SimpleNamespace(resized_image=MagicMock(), bucket=SimpleNamespace(num_grid_per_side=2))
        model.processor.prepare_image.return_value = fake_item
        model.processor.prepare_text_inputs.return_value = {
            "input_ids": torch.tensor([[1, 9, 9, 9, 5]], dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, 2, 6]], dtype=torch.int64),
        }
        model.processor.image_processor.return_value = {
            "pixel_values": torch.zeros(4, 3),
            "image_grid_thw": torch.tensor([[1, 2, 6]], dtype=torch.int64),
        }
        vision_feats = embeds[0, 1:4].clone()
        with (
            patch("tiiny_example.llm.qwen3_5.model.resolve_qwen_vision_head_dims", return_value=(4, 4)),
            patch("tiiny_example.llm.qwen3_5.model.build_dynamic_qwen_vision_inputs", return_value=({}, 3)),
            patch("tiiny_example.llm.qwen3_5.model.run_dynamic_vision", return_value={"image_embeds": vision_feats}),
            patch("tiiny_example.llm.qwen3_5.model.get_mrope_position_ids", return_value=positions),
        ):
            img_text, img_stats = model.generate_images("describe", [MagicMock()], max_new_tokens=7, use_mtp=True)
        self.assertEqual(img_text, mtp_text)
        self.assertIn("vision_seconds", img_stats)
        self.assertIn("verify_steps", img_stats)

    def test_mtp_catchup_falls_back_to_mtp_decode_when_near_context_limit(self) -> None:
        mc_pm, mc_in, mc_out = _mtp_port_specs(seq_len=6, hidden_size=4, vocab_size=12, with_logits=False)
        target_map = {4: 1, 5: 2, 6: 3, 7: 4, 8: 5}
        draft_map = {5: 2, 6: 3, 7: 8, 8: 9}

        def make_fn(m):
            def _fn(valid_pos: int, _s: float, _p: int) -> np.ndarray:
                scores = np.full(12, -5.0, dtype=np.float16)
                scores[m.get(valid_pos, 1)] = 5.0
                return scores

            return _fn

        model = _make_stateful_mtp_model(
            context_length=10,
            num_draft_tokens=4,
            target_logits_fn=make_fn(target_map),
            draft_logits_fn=make_fn(draft_map),
        )
        model.mtp_catchup = _RecordingCraftSession(
            _MockRuntimeModel(
                mc_in,
                mc_out,
                prefix="wide_catchup",
                dummy_inputs={phys for _, phys, _ in mc_pm.cache_ports},
            ),
            mc_pm,
        )
        model.mtp_prefill.bind_shared_caches(model.mtp_catchup)
        model.preprocess_prompt = lambda _: torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

        ref_text, _ = model.generate("p", max_new_tokens=5, use_mtp=False)
        model.mtp_catchup.calls.clear()
        model.mtp_decode.calls.clear()
        mtp_text, stats = model.generate("p", max_new_tokens=5, use_mtp=True)
        self.assertEqual(mtp_text, ref_text)
        self.assertEqual(stats["accepted_drafts_total"], 2)
        self.assertEqual(len(model.mtp_catchup.calls), 0)
        catchup_decode_calls = [c for c in model.mtp_decode.calls if c[1] == ()]
        self.assertEqual(len(catchup_decode_calls), 2)
        self.assertEqual([c[0]["valid"].item() for c in catchup_decode_calls], [5, 6])

    def test_load_package_with_mtp_config_and_demo_flag(self) -> None:
        from tiiny_example.llm.qwen3_5 import demo

        pf_pm, pf_in, pf_out = _target_port_specs(
            seq_len=4, hidden_size=4, vocab_size=8, linear_layers=(0, 2), mode="prefill"
        )
        vf_pm, vf_in, vf_out = _target_port_specs(
            seq_len=5, hidden_size=4, vocab_size=8, linear_layers=(0, 2), mode="verify"
        )
        gc_pm, gc_in, gc_out = _gdn_commit_port_specs(verify_length=5, hidden_size=4, linear_layers=(0, 2))
        de_pm, de_in, de_out = _target_port_specs(
            seq_len=1, hidden_size=4, vocab_size=8, linear_layers=(0, 2), mode="decode"
        )
        mp_pm, mp_in, mp_out = _mtp_port_specs(seq_len=4, hidden_size=4, vocab_size=8, with_logits=False)
        mc_pm, mc_in, mc_out = _mtp_port_specs(seq_len=4, hidden_size=4, vocab_size=8, with_logits=False)
        md_pm, md_in, md_out = _mtp_port_specs(seq_len=1, hidden_size=4, vocab_size=8, with_logits=True)

        spec_by_stem = {
            "prefill.hmm": (pf_pm, pf_in, pf_out),
            "verify.hmm": (vf_pm, vf_in, vf_out),
            "gdn_commit.hmm": (gc_pm, gc_in, gc_out),
            "decode.hmm": (de_pm, de_in, de_out),
            "mtp_prefill.hmm": (mp_pm, mp_in, mp_out),
            "mtp_catchup.hmm": (mc_pm, mc_in, mc_out),
            "mtp_decode.hmm": (md_pm, md_in, md_out),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer").mkdir()
            for stem, (pm, _, _) in spec_by_stem.items():
                (root / stem).write_bytes(b"")
                (root / f"{stem}.ports.json").write_text(json.dumps(pm.metadata), encoding="utf-8")

            config = {
                "context_length": 32,
                "prefill_path": "prefill.hmm",
                "prefill_ports_path": "prefill.hmm.ports.json",
                "verify_path": "verify.hmm",
                "verify_ports_path": "verify.hmm.ports.json",
                "decode_path": "decode.hmm",
                "decode_ports_path": "decode.hmm.ports.json",
                "mtp": {
                    "num_draft_tokens": 4,
                    "verify_length": 5,
                    "commit_path": "gdn_commit.hmm",
                    "commit_ports_path": "gdn_commit.hmm.ports.json",
                    "prefill_path": "mtp_prefill.hmm",
                    "prefill_ports_path": "mtp_prefill.hmm.ports.json",
                    "catchup_path": "mtp_catchup.hmm",
                    "catchup_ports_path": "mtp_catchup.hmm.ports.json",
                    "decode_path": "mtp_decode.hmm",
                    "decode_ports_path": "mtp_decode.hmm.ports.json",
                },
                "tokenizer_dir": "tokenizer",
                "embedding_path": "embed.safetensors",
            }
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

            dummy_records: dict[str, list[str]] = {}

            class _FakeOption:
                def __init__(self, _wm) -> None:
                    self.dummies: list[str] = []

                def set_dummy_tensors(self, names: list[str]) -> None:
                    self.dummies = list(names)

            fake_runtime = MagicMock()
            fake_runtime.Option.side_effect = _FakeOption

            def _fake_load(path: str, option: _FakeOption) -> _MockRuntimeModel:
                stem = Path(path).name
                dummy_records[stem] = list(option.dummies)
                _, ins, outs = spec_by_stem[stem]
                return _MockRuntimeModel(ins, outs, prefix=stem, dummy_inputs=set(option.dummies))

            fake_runtime.load.side_effect = _fake_load
            fake_tokenizer = MagicMock()
            fake_tokenizer.eos_token_id = 7

            with (
                patch.dict("sys.modules", tiiny_runtime=fake_runtime),
                patch("tiiny_example.llm.qwen3_5.model.install_weight_packages"),
                patch("tiiny_example.llm.qwen3_5.model.build_tokenizer_from_dir", return_value=fake_tokenizer),
                patch(
                    "tiiny_example.llm.qwen3_5.model.load_file",
                    return_value={"weight": torch.zeros(8, 4, dtype=torch.float16)},
                ),
            ):
                with Qwen3_5Model(root) as loaded:
                    self.assertIsNotNone(loaded.state_pool)
                    self.assertIsNotNone(loaded.gdn_commit)
                    self.assertEqual(loaded.num_draft_tokens, 4)
                    self.assertEqual(loaded.verify_length, 5)
                    self.assertEqual(loaded.mtp_prefill_length, 4)
                    self.assertEqual(dummy_records["prefill.hmm"], [])
                    self.assertEqual(dummy_records["mtp_prefill.hmm"], [])
                    self.assertTrue(len(dummy_records["verify.hmm"]) > 0)
                    self.assertTrue(len(dummy_records["decode.hmm"]) > 0)
                    self.assertTrue(len(dummy_records["mtp_catchup.hmm"]) > 0)
                    self.assertTrue(len(dummy_records["mtp_decode.hmm"]) > 0)
                    # gdn_commit dummy_inputs must include BOTH its cache ports AND the 3 rollback inputs.
                    expected_commit_dummies = {p for _, p, _ in gc_pm.cache_ports} | {
                        gc_pm.resolve_input(n) for n in VERIFY_ROLLBACK_PORTS
                    }
                    self.assertEqual(set(dummy_records["gdn_commit.hmm"]), expected_commit_dummies)
                    # Verify's rollback outputs are zero-copy bound to gdn_commit's inputs.
                    for name in VERIFY_ROLLBACK_PORTS:
                        self.assertIs(
                            loaded.gdn_commit.model.get_dev_input(gc_pm.resolve_input(name)),
                            loaded.verify.model.get_dev_output(vf_pm.resolve_output(name)),
                        )
                    # Shared MTP caches are bound.
                    self.assertIs(
                        loaded.mtp_prefill.model.get_dev_input("mtp_key"),
                        loaded.mtp_catchup.model.get_dev_input("mtp_key"),
                    )
                    self.assertIs(
                        loaded.mtp_prefill.model.get_dev_input("mtp_key"),
                        loaded.mtp_decode.model.get_dev_input("mtp_key"),
                    )
                self.assertTrue(loaded.state_pool._closed)

        fake_model = MagicMock()
        fake_model.__enter__.return_value = fake_model
        fake_model.generate.return_value = (
            "hello",
            {
                "prompt_tokens": 3,
                "generated_tokens": 1,
                "prefill_seconds": 0.1,
                "decode_seconds": 0.0,
                "prefill_tps": 30.0,
                "decode_tps": 0.0,
                "total_seconds": 0.1,
            },
        )
        with (
            patch("sys.argv", ["demo", "--model-dir", "/tmp/pkg", "--no-mtp"]),
            patch.object(demo, "Qwen3_5Model", return_value=fake_model),
            patch.object(demo, "report_generation"),
        ):
            demo.main()
        self.assertFalse(fake_model.generate.call_args.kwargs["use_mtp"])


if __name__ == "__main__":
    unittest.main()
