"""Zero-copy device buffer pool for Qwen3.5 hybrid recurrent state across prefill/verify/commit/decode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from tiiny_example.common.runtime.craft import CraftSession


_RECURRENT_ROLES = ("conv", "state")
VERIFY_ROLLBACK_PORTS: tuple[str, ...] = ("gdn_conv", "gdn_kw", "gdn_da")


@dataclass(frozen=True)
class _RecurrentSlot:
    role: str
    occurrence: int
    prefill_in: str
    verify_in: str
    commit_in: str
    decode_in: str
    initial_prefill_in: Any


def _index_recurrent_inputs(session: CraftSession) -> dict[tuple[str, int], str]:
    counts: dict[str, int] = {}
    indexed: dict[tuple[str, int], str] = {}
    for role, phys_name, _ in session.port_map.cache_ports:
        if role not in _RECURRENT_ROLES:
            continue
        occurrence = counts.get(role, 0)
        counts[role] = occurrence + 1
        indexed[(role, occurrence)] = phys_name
    return indexed


def _tensor_layout_sig(info: Any) -> tuple[tuple[int, ...], Any, Any, Any]:
    return (tuple(info.shape), info.dtype, getattr(info, "mem_size", None), getattr(info, "format", None))


def _validate_rollback_bindings(verify: CraftSession, gdn_commit: CraftSession) -> None:
    verify.require_outputs(VERIFY_ROLLBACK_PORTS)
    gdn_commit.require_inputs(VERIFY_ROLLBACK_PORTS)
    for name in VERIFY_ROLLBACK_PORTS:
        verify_phys = verify.port_map.resolve_output(name)
        commit_phys = gdn_commit.port_map.resolve_input(name)
        src_sig = _tensor_layout_sig(verify.model.get_output_info(verify_phys))
        dst_sig = _tensor_layout_sig(gdn_commit.model.get_input_info(commit_phys))
        if src_sig != dst_sig:
            raise ValueError(
                f"Incompatible rollback buffer layout for {name!r}: "
                f"verify.{verify_phys} ({src_sig}) vs gdn_commit.{commit_phys} ({dst_sig})"
            )


class HybridStatePool:
    """Coordinate zero-copy device pointer rotation for hybrid recurrent caches.

    Keeps ``prefill``, ``verify`` (width ``M``), ``gdn_commit``, and ``decode``
    pointing at the same active ``conv`` and ``state`` device buffers while
    guaranteeing that no graph run ever aliases an input buffer with one of its
    own outputs.
    """

    def __init__(
        self,
        prefill: CraftSession,
        verify: CraftSession,
        gdn_commit: CraftSession,
        decode: CraftSession,
        verify_length: int,
    ) -> None:
        if verify_length < 1:
            raise ValueError(f"verify_length must be positive, got {verify_length}")
        self.prefill = prefill
        self.verify = verify
        self.gdn_commit = gdn_commit
        self.decode = decode
        self.verify_length = int(verify_length)
        self._closed = False

        prefill_inputs = _index_recurrent_inputs(prefill)
        verify_inputs = _index_recurrent_inputs(verify)
        commit_inputs = _index_recurrent_inputs(gdn_commit)
        decode_inputs = _index_recurrent_inputs(decode)
        for label, other_inputs in (
            ("verify", verify_inputs),
            ("gdn_commit", commit_inputs),
            ("decode", decode_inputs),
        ):
            if prefill_inputs.keys() != other_inputs.keys():
                diff = sorted(prefill_inputs.keys() ^ other_inputs.keys())
                raise ValueError(f"Incompatible recurrent cache ports between prefill and {label}: {diff}")

        gdn_commit.require_inputs(("step_onehot",))
        step_shape = tuple(gdn_commit.input_shape("step_onehot"))
        expected_step_shape = (1, 1, self.verify_length, 1)
        if step_shape != expected_step_shape:
            raise ValueError(f"gdn_commit step_onehot shape {step_shape}, expected {expected_step_shape}")
        _validate_rollback_bindings(verify, gdn_commit)

        slots: list[_RecurrentSlot] = []
        commit_bindings: list[tuple[str, str]] = []
        for role in _RECURRENT_ROLES:
            occurrences = sorted(occ for r, occ in prefill_inputs if r == role)
            for occ in occurrences:
                key = (role, occ)
                prefill_in = prefill_inputs[key]
                verify_in = verify_inputs[key]
                commit_in = commit_inputs[key]
                decode_in = decode_inputs[key]
                if commit_in not in gdn_commit._state_pairs:
                    raise ValueError(f"gdn_commit recurrent input {commit_in!r} ({key}) is missing a state output pair")
                if prefill.input_shape(prefill_in) != gdn_commit.input_shape(commit_in) or prefill.input_dtype(
                    prefill_in
                ) != gdn_commit.input_dtype(commit_in):
                    raise ValueError(f"Incompatible recurrent cache buffers {prefill_in} and {commit_in}")
                slots.append(
                    _RecurrentSlot(
                        role=role,
                        occurrence=occ,
                        prefill_in=prefill_in,
                        verify_in=verify_in,
                        commit_in=commit_in,
                        decode_in=decode_in,
                        initial_prefill_in=prefill.model.get_dev_input(prefill_in),
                    )
                )
                commit_bindings.append((prefill_in, commit_in))
        self._slots: tuple[_RecurrentSlot, ...] = tuple(slots)
        self._commit_bindings: tuple[tuple[str, str], ...] = tuple(commit_bindings)
        self._initial_prefill_outputs: dict[str, Any] = dict(prefill._initial_outputs)
        self._initial_commit_outputs: dict[str, Any] = dict(gdn_commit._initial_outputs)
        self._initial_decode_outputs: dict[str, Any] = dict(decode._initial_outputs)
        self._step_onehots: tuple[torch.Tensor, ...] = tuple(
            F.one_hot(torch.tensor([step], dtype=torch.long), num_classes=self.verify_length)
            .to(torch.float16)
            .reshape(1, 1, self.verify_length, 1)
            .contiguous()
            for step in range(self.verify_length)
        )

        # Bind all shared caches and zero-copy rollback buffers immediately so sessions are live.
        self._bind_all()

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    def _bind_all(self) -> None:
        self.prefill.bind_shared_caches(self.verify)
        self.prefill.bind_shared_caches(self.decode)
        # gdn_commit carries only recurrent (conv/state) ports, not full-attention KV caches.
        self.prefill.share_inputs(self.gdn_commit, self._commit_bindings)
        for name in VERIFY_ROLLBACK_PORTS:
            verify_phys = self.verify.port_map.resolve_output(name)
            self.gdn_commit.set_runtime_input(name, self.verify.model.get_dev_output(verify_phys))

    def _restore_initial_buffers(self) -> None:
        for slot in self._slots:
            self.prefill.model.set_dev_input(slot.prefill_in, slot.initial_prefill_in)
            self.verify.model.set_dev_input(slot.verify_in, slot.initial_prefill_in)
            self.gdn_commit.model.set_dev_input(slot.commit_in, slot.initial_prefill_in)
            self.decode.model.set_dev_input(slot.decode_in, slot.initial_prefill_in)
        for phys_out, buf in self._initial_prefill_outputs.items():
            self.prefill.model.set_dev_output(phys_out, buf)
        for phys_out, buf in self._initial_commit_outputs.items():
            self.gdn_commit.model.set_dev_output(phys_out, buf)
        for phys_out, buf in self._initial_decode_outputs.items():
            self.decode.model.set_dev_output(phys_out, buf)
        self.prefill._last_state.clear()
        self.verify._last_state.clear()
        self.gdn_commit._last_state.clear()
        self.decode._last_state.clear()

    def reset(self) -> None:
        """Return every device buffer to its original owner, zero caches, and re-bind."""
        if self._closed:
            raise RuntimeError("HybridStatePool is closed")
        self._restore_initial_buffers()
        self.prefill.reset_caches()
        self._bind_all()

    def commit_verify(self, step_idx: int) -> None:
        """Run ``gdn_commit`` on-device for ``step_idx`` and propagate its rotated recurrent buffers."""
        if self._closed:
            raise RuntimeError("HybridStatePool is closed")
        if not 0 <= step_idx < self.verify_length:
            raise ValueError(f"step_idx {step_idx} out of range [0, {self.verify_length})")
        self.gdn_commit.run_named({"step_onehot": self._step_onehots[step_idx]}, outputs=())
        for slot in self._slots:
            current = self.gdn_commit.model.get_dev_input(slot.commit_in)
            self.prefill.model.set_dev_input(slot.prefill_in, current)
            self.verify.model.set_dev_input(slot.verify_in, current)
            self.decode.model.set_dev_input(slot.decode_in, current)

    def sync_from_decode(self) -> None:
        """Propagate ``decode``'s post-sync rotated recurrent inputs to ``prefill``, ``verify``, and ``gdn_commit``."""
        if self._closed:
            raise RuntimeError("HybridStatePool is closed")
        for slot in self._slots:
            current = self.decode.model.get_dev_input(slot.decode_in)
            self.prefill.model.set_dev_input(slot.prefill_in, current)
            self.verify.model.set_dev_input(slot.verify_in, current)
            self.gdn_commit.model.set_dev_input(slot.commit_in, current)

    def close(self) -> None:
        """Restore original device buffer ownership and drop buffer references before teardown."""
        if self._closed:
            return
        self._closed = True
        if (
            self.prefill.model is not None
            and self.verify.model is not None
            and self.gdn_commit.model is not None
            and self.decode.model is not None
        ):
            self._restore_initial_buffers()
        self._slots = ()
        self._commit_bindings = ()
        self._initial_prefill_outputs.clear()
        self._initial_commit_outputs.clear()
        self._initial_decode_outputs.clear()
