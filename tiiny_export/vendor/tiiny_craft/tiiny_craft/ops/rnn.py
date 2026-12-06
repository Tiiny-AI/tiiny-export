"""Static recurrent scans with explicit transposed gate parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from ..backends.mlir import rnn as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from ..weights.specs import Weight
from .lut import LUTTable


@operation(_mlir._binary)
def _binary(lhs: Tensor, rhs: Tensor, kind: Any) -> Tensor: ...


@dataclass(frozen=True)
class _RecurrentScan:
    """Shared FP16 projection, direction and time-step construction.

    Public subclasses provide explicit GRU/LSTM state signatures. Time steps
    are statically expanded; no fused kernel or scheduler reuse is implied.
    """

    chunk_size: int = 32
    output_sequence: int = 1
    direction: Literal["forward", "reverse", "bidirectional"] = "forward"
    batch_directions: int = 0
    linear_before_reset: ClassVar[int] = 1
    state_is_cache: ClassVar[bool] = False
    returns_state: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or not 1 <= self.chunk_size <= 64:
            raise ValueError("chunk_size must be an integer in [1,64]")
        for flag in (self.output_sequence, self.batch_directions, self.linear_before_reset):
            if not isinstance(flag, (int, bool)) or flag not in (0, 1):
                raise ValueError("RNN flags must be 0 or 1")
        if self.direction not in ("forward", "reverse", "bidirectional"):
            raise ValueError("invalid RNN direction")
        if self.batch_directions and self.direction != "bidirectional":
            raise ValueError("batch_directions requires bidirectional")

    @operation(_mlir.lower_recurrent_scan_apply)
    def _apply(
        self,
        x: Tensor,
        W: Tensor | Weight,
        R: Tensor | Weight,
        Wb: Tensor | Weight,
        Rb: Tensor | Weight,
        initial_h: Tensor,
        initial_c: Tensor | None = None,
        *,
        sigmoid_table: LUTTable | Tensor,
        tanh_table: LUTTable | Tensor,
    ) -> tuple[Tensor, ...]: ...

    @operation(_mlir.lower_recurrent_scan_run)
    def _run(
        self,
        x: Tensor,
        w: Tensor,
        r: Tensor,
        wb: Tensor,
        rb: Tensor,
        state: Tensor,
        cell: Tensor | None = None,
        *,
        reverse: bool,
        sigmoid_table: Tensor,
        tanh_table: Tensor,
    ) -> tuple[Tensor, ...]: ...


@dataclass(frozen=True)
class GRUScan(_RecurrentScan):
    """Batch-major GRU, gate order z/r/n. See _RecurrentScan for static scheduling."""

    linear_before_reset: int = 1

    @operation(_mlir.lower_gru_scan)
    def __call__(
        self,
        x: Tensor,
        W: Tensor | Weight,
        R: Tensor | Weight,
        Wb: Tensor | Weight,
        Rb: Tensor | Weight,
        initial_h: Tensor,
        *,
        sigmoid_table: LUTTable | Tensor,
        tanh_table: LUTTable | Tensor,
    ) -> tuple[Tensor, ...]: ...


@dataclass(frozen=True)
class LSTMScan(_RecurrentScan):
    """Batch-major FP16 LSTM, transposed i/f/g/o weights, explicit hidden/cell.

    W:[I,4H], R:[H,4H], biases:[4H], initial_h/initial_c:[B,H].
    Bidirectional parameters and states add a leading dimension 2.
    Returns (sequence, final_h, final_c), or (final_h, final_c) when output_sequence=0.
    Static time expansion; no peepholes, projections or implicit state mutation.
    """

    @operation(_mlir.lower_lstm_scan)
    def __call__(
        self,
        x: Tensor,
        W: Tensor | Weight,
        R: Tensor | Weight,
        Wb: Tensor | Weight,
        Rb: Tensor | Weight,
        initial_h: Tensor,
        initial_c: Tensor,
        *,
        sigmoid_table: LUTTable | Tensor,
        tanh_table: LUTTable | Tensor,
    ) -> tuple[Tensor, ...]: ...
