"""Native Craft 2-layer LSTM + TDT joint graph for Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    QuantizationPolicy,
    Slice,
    Tensor,
    WeightQuantization,
    add,
    chunk,
    component,
    concat,
    define,
    mul,
    nn,
    program,
    relu,
    sigmoid,
    tanh,
)
from tiiny_export.exporters.common.craft import CraftGraphSpec, default_cpp_v2_build_options

from .weights import PARAKEET_PREFIX


_PRED_HIDDEN = 640
_LOGITS_DIM = 8198
_LOGITS_PAD = 8256  # multiple of 64


def _policy(bits: int, act_bits: int = 8) -> QuantizationPolicy | None:
    if bits < 16:
        return QuantizationPolicy(weights=WeightQuantization(bits), activations=ActivationQuantization(bits=act_bits))
    return None


class ParakeetTDTDecoderJointStage(nn.Module):
    def __init__(self, *, bits: int = 8, act_bits: int = 8) -> None:
        pol = _policy(bits, act_bits)
        self.ih0 = nn.Linear(_PRED_HIDDEN, 4 * _PRED_HIDDEN, bias=True, precision=pol)
        self.hh0 = nn.Linear(_PRED_HIDDEN, 4 * _PRED_HIDDEN, bias=False, precision=pol)
        self.ih1 = nn.Linear(_PRED_HIDDEN, 4 * _PRED_HIDDEN, bias=True, precision=pol)
        self.hh1 = nn.Linear(_PRED_HIDDEN, 4 * _PRED_HIDDEN, bias=False, precision=pol)
        self.joint_pred = nn.Linear(_PRED_HIDDEN, _PRED_HIDDEN, bias=True, precision=pol)
        self.joint_net = nn.Linear(_PRED_HIDDEN, _LOGITS_PAD, bias=True, precision=pol)

        self.slice_0 = Slice(0, 0, 1)
        self.slice_1 = Slice(0, 1, 2)
        self.slice_logits = Slice(2, 0, _LOGITS_DIM)

        self.set_checkpoint_bindings(
            {
                "ih0.weight": CheckpointBinding("decoder.prediction.dec_rnn.lstm.weight_ih_l0", absolute=True),
                "ih0.bias": CheckpointBinding(
                    f"{PARAKEET_PREFIX}lstm_bias|decoder.prediction.dec_rnn.lstm.bias_ih_l0|decoder.prediction.dec_rnn.lstm.bias_hh_l0",
                    absolute=True,
                ),
                "hh0.weight": CheckpointBinding("decoder.prediction.dec_rnn.lstm.weight_hh_l0", absolute=True),
                "ih1.weight": CheckpointBinding("decoder.prediction.dec_rnn.lstm.weight_ih_l1", absolute=True),
                "ih1.bias": CheckpointBinding(
                    f"{PARAKEET_PREFIX}lstm_bias|decoder.prediction.dec_rnn.lstm.bias_ih_l1|decoder.prediction.dec_rnn.lstm.bias_hh_l1",
                    absolute=True,
                ),
                "hh1.weight": CheckpointBinding("decoder.prediction.dec_rnn.lstm.weight_hh_l1", absolute=True),
                "joint_pred.weight": CheckpointBinding("joint.pred.weight", absolute=True),
                "joint_pred.bias": CheckpointBinding("joint.pred.bias", absolute=True),
                "joint_net.weight": CheckpointBinding(
                    f"{PARAKEET_PREFIX}pad2d|{_LOGITS_PAD}|{_PRED_HIDDEN}|joint.joint_net.2.weight", absolute=True
                ),
                "joint_net.bias": CheckpointBinding(
                    f"{PARAKEET_PREFIX}pad1d|{_LOGITS_PAD}|joint.joint_net.2.bias", absolute=True
                ),
            }
        )

    def _lstm_step(self, x: Tensor, h: Tensor, c: Tensor, ih: nn.Linear, hh: nn.Linear) -> tuple[Tensor, Tensor]:
        gates = add(ih(x), hh(h))
        i_g, f_g, g_g, o_g = chunk(gates, 4, dim=2)
        c_next = add(mul(sigmoid(f_g), c), mul(sigmoid(i_g), tanh(g_g)))
        h_next = mul(sigmoid(o_g), tanh(c_next))
        return h_next, c_next

    @component(checkpoint="")
    def forward(
        self, embedding: Tensor, encoder_frame: Tensor, hidden: Tensor, cell: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        h0 = self.slice_0(hidden)
        h1 = self.slice_1(hidden)
        c0 = self.slice_0(cell)
        c1 = self.slice_1(cell)

        h0_out, c0_out = self._lstm_step(embedding, h0, c0, self.ih0, self.hh0)
        h1_out, c1_out = self._lstm_step(h0_out, h1, c1, self.ih1, self.hh1)

        proj = self.joint_pred(h1_out)
        logits = self.slice_logits(self.joint_net(relu(add(proj, encoder_frame))))
        hidden_out = concat([h0_out, h1_out], dim=0)
        cell_out = concat([c0_out, c1_out], dim=0)
        return logits, hidden_out, cell_out


class ParakeetTDTDecoderJointModel(nn.Module):
    def __init__(self, *, bits: int = 8, act_bits: int = 8) -> None:
        self.stage = ParakeetTDTDecoderJointStage(bits=bits, act_bits=act_bits)

    @program
    def forward(self, embedding: Tensor, encoder_frame: Tensor, hidden: Tensor, cell: Tensor) -> dict[str, Tensor]:
        logits, hidden_out, cell_out = self.stage(embedding, encoder_frame, hidden, cell)
        return {"logits": logits, "h_out": hidden_out, "c_out": cell_out}


def build_parakeet_decoder_joint_spec(*, graph_name: str, bits: int = 8, act_bits: int = 8) -> CraftGraphSpec:
    model = ParakeetTDTDecoderJointModel(bits=bits, act_bits=act_bits)
    definition = define(
        model,
        tir.TensorSpec((1, 1, _PRED_HIDDEN), "float16"),
        tir.TensorSpec((1, 1, _PRED_HIDDEN), "float16"),
        tir.TensorSpec((2, 1, _PRED_HIDDEN), "float16"),
        tir.TensorSpec((2, 1, _PRED_HIDDEN), "float16"),
    )
    return CraftGraphSpec(
        component="decoder_joint",
        bucket="__default__",
        name=graph_name,
        weight_group="decoder_joint",
        program=definition.program,
        registry=definition.weight_registry,
        compile_options=default_cpp_v2_build_options(),
    )
