"""Native Craft FastConformer encoder for Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

import math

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
    matmul,
    mul,
    nn,
    program,
    relu,
    reshape,
    sigmoid,
    silu,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft import CraftGraphSpec, default_cpp_v2_build_options

from .weights import PARAKEET_PREFIX


_D_MODEL = 1024
_N_HEADS = 8
_D_HEAD = _D_MODEL // _N_HEADS
_FF_DIM = _D_MODEL * 4
_CONV_KERNEL = 9
_SUB_CH = 256
_PRED_HIDDEN = 640


def subsample_widths(mel_width: int) -> tuple[int, int, int]:
    w = mel_width
    ws: list[int] = []
    for _ in range(3):
        w = (w + 2 - 3) // 2 + 1
        ws.append(w)
    return ws[0], ws[1], ws[2]


def _policy(bits: int, act_bits: int = 8) -> QuantizationPolicy | None:
    if bits < 16:
        return QuantizationPolicy(weights=WeightQuantization(bits), activations=ActivationQuantization(bits=act_bits))
    return None


class ParakeetSubsampleStage(nn.Module):
    def __init__(self, *, mel_width: int, bits: int = 8, act_bits: int = 8) -> None:
        self.mel_width = mel_width
        self.w1, self.w2, self.w3 = subsample_widths(mel_width)
        pol = _policy(bits, act_bits)
        self.conv0 = nn.Conv2d(1, _SUB_CH, 3, stride=2, padding=1, bias=True, precision=None)
        self.conv2 = nn.Conv2d(_SUB_CH, _SUB_CH, 3, stride=2, padding=1, groups=_SUB_CH, bias=True, precision=None)
        self.conv3 = nn.Conv2d(_SUB_CH, _SUB_CH, 1, bias=True, precision=pol)
        self.conv5 = nn.Conv2d(_SUB_CH, _SUB_CH, 3, stride=2, padding=1, groups=_SUB_CH, bias=True, precision=None)
        self.conv6 = nn.Conv2d(_SUB_CH, _SUB_CH, 1, bias=True, precision=pol)
        self.out = nn.Linear(_SUB_CH * 16, _D_MODEL, bias=True, precision=pol)

        self.set_checkpoint_bindings(
            {
                "conv0.weight": CheckpointBinding("encoder.pre_encode.conv.0.weight", absolute=True),
                "conv0.bias": CheckpointBinding("encoder.pre_encode.conv.0.bias", absolute=True),
                "conv2.weight": CheckpointBinding("encoder.pre_encode.conv.2.weight", absolute=True),
                "conv2.bias": CheckpointBinding("encoder.pre_encode.conv.2.bias", absolute=True),
                "conv3.weight": CheckpointBinding("encoder.pre_encode.conv.3.weight", absolute=True),
                "conv3.bias": CheckpointBinding("encoder.pre_encode.conv.3.bias", absolute=True),
                "conv5.weight": CheckpointBinding("encoder.pre_encode.conv.5.weight", absolute=True),
                "conv5.bias": CheckpointBinding("encoder.pre_encode.conv.5.bias", absolute=True),
                "conv6.weight": CheckpointBinding("encoder.pre_encode.conv.6.weight", absolute=True),
                "conv6.bias": CheckpointBinding("encoder.pre_encode.conv.6.bias", absolute=True),
                "out.weight": CheckpointBinding("encoder.pre_encode.out.weight", absolute=True),
                "out.bias": CheckpointBinding("encoder.pre_encode.out.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(
        self,
        mel: Tensor,
        keep_mel: Tensor,
        keep_s1: Tensor,
        keep_s2: Tensor,
        keep_s3: Tensor,
    ) -> Tensor:
        W, W1, W2, W3 = self.mel_width, self.w1, self.w2, self.w3
        x = reshape(transpose(mel, (0, 2, 1)), (1, 1, W, 128))
        km = reshape(keep_mel, (1, 1, W, 1))
        k1 = reshape(keep_s1, (1, 1, W1, 1))
        k2 = reshape(keep_s2, (1, 1, W2, 1))
        k3 = reshape(keep_s3, (1, 1, W3, 1))

        x = relu(self.conv0(mul(x, km)))
        x = self.conv2(mul(x, k1))
        x = relu(self.conv3(mul(x, k2)))
        x = self.conv5(mul(x, k2))
        x = mul(relu(self.conv6(mul(x, k3))), k3)

        x = reshape(transpose(x, (0, 2, 1, 3)), (1, W3, _SUB_CH * 16))
        return self.out(x)


class ParakeetConformerLayerStage(nn.Module):
    def __init__(self, *, layer_idx: int, frames: int, bits: int = 8, act_bits: int = 8) -> None:
        self.frames = frames
        self.scale = 1.0 / math.sqrt(_D_HEAD)
        pol = _policy(bits, act_bits)

        self.norm_ff1 = nn.LayerNorm(_D_MODEL)
        self.ff1_l1 = nn.Linear(_D_MODEL, _FF_DIM, bias=False, precision=pol)
        self.ff1_l2 = nn.Linear(_FF_DIM, _D_MODEL, bias=False, precision=pol)

        self.norm_attn = nn.LayerNorm(_D_MODEL)
        self.linear_q = nn.Linear(_D_MODEL, _D_MODEL, bias=False, precision=pol)
        self.linear_k = nn.Linear(_D_MODEL, _D_MODEL, bias=False, precision=pol)
        self.linear_v = nn.Linear(_D_MODEL, _D_MODEL, bias=False, precision=pol)
        self.linear_out = nn.Linear(_D_MODEL, _D_MODEL, bias=False, precision=pol)
        p = f"encoder.layers.{layer_idx}"
        self.pos_bias_u = nn.Parameter(
            (1, 1, _N_HEADS, _D_HEAD),
            binding=CheckpointBinding(f"{PARAKEET_PREFIX}unsqueeze_uv|{p}.self_attn.pos_bias_u", absolute=True),
        )
        self.pos_bias_v = nn.Parameter(
            (1, 1, _N_HEADS, _D_HEAD),
            binding=CheckpointBinding(f"{PARAKEET_PREFIX}unsqueeze_uv|{p}.self_attn.pos_bias_v", absolute=True),
        )
        self._pos_proj_name = f"pos_proj_t_{frames}"
        setattr(self, self._pos_proj_name, nn.Parameter(
            (1, _N_HEADS, _D_HEAD, 2 * frames - 1),
            binding=CheckpointBinding(
                f"{PARAKEET_PREFIX}pos_proj_t|{frames}|{p}.self_attn.linear_pos.weight", absolute=True
            ),
        ))

        self.norm_conv = nn.LayerNorm(_D_MODEL)
        self.pw1 = nn.Linear(_D_MODEL, _D_MODEL * 2, bias=False, precision=pol)
        self.dwconv = nn.Conv1d(
            _D_MODEL, _D_MODEL, _CONV_KERNEL, padding=_CONV_KERNEL // 2, groups=_D_MODEL, bias=True, precision=None
        )
        self.pw2 = nn.Linear(_D_MODEL, _D_MODEL, bias=False, precision=pol)

        self.norm_ff2 = nn.LayerNorm(_D_MODEL)
        self.ff2_l1 = nn.Linear(_D_MODEL, _FF_DIM, bias=False, precision=pol)
        self.ff2_l2 = nn.Linear(_FF_DIM, _D_MODEL, bias=False, precision=pol)
        self.norm_out = nn.LayerNorm(_D_MODEL)

        T = frames
        self.slice_zcol = Slice(3, 0, 1)
        self.slice_shift = Slice(2, 1, 2 * T)
        self.slice_bd = Slice(3, 0, T)

        self.set_checkpoint_bindings(
            {
                "norm_ff1.weight": CheckpointBinding(f"{p}.norm_feed_forward1.weight", absolute=True),
                "norm_ff1.bias": CheckpointBinding(f"{p}.norm_feed_forward1.bias", absolute=True),
                "ff1_l1.weight": CheckpointBinding(f"{p}.feed_forward1.linear1.weight", absolute=True),
                "ff1_l2.weight": CheckpointBinding(f"{p}.feed_forward1.linear2.weight", absolute=True),
                "norm_attn.weight": CheckpointBinding(f"{p}.norm_self_att.weight", absolute=True),
                "norm_attn.bias": CheckpointBinding(f"{p}.norm_self_att.bias", absolute=True),
                "linear_q.weight": CheckpointBinding(f"{p}.self_attn.linear_q.weight", absolute=True),
                "linear_k.weight": CheckpointBinding(f"{p}.self_attn.linear_k.weight", absolute=True),
                "linear_v.weight": CheckpointBinding(f"{p}.self_attn.linear_v.weight", absolute=True),
                "linear_out.weight": CheckpointBinding(f"{p}.self_attn.linear_out.weight", absolute=True),
                "norm_conv.weight": CheckpointBinding(f"{p}.norm_conv.weight", absolute=True),
                "norm_conv.bias": CheckpointBinding(f"{p}.norm_conv.bias", absolute=True),
                "pw1.weight": CheckpointBinding(
                    f"{PARAKEET_PREFIX}squeeze_pw|{p}.conv.pointwise_conv1.weight", absolute=True
                ),
                "dwconv.weight": CheckpointBinding(
                    f"{PARAKEET_PREFIX}bnfold1d_w|{p}.conv.depthwise_conv.weight|{p}.conv.batch_norm", absolute=True
                ),
                "dwconv.bias": CheckpointBinding(f"{PARAKEET_PREFIX}bnfold1d_b|{p}.conv.batch_norm", absolute=True),
                "pw2.weight": CheckpointBinding(
                    f"{PARAKEET_PREFIX}squeeze_pw|{p}.conv.pointwise_conv2.weight", absolute=True
                ),
                "norm_ff2.weight": CheckpointBinding(f"{p}.norm_feed_forward2.weight", absolute=True),
                "norm_ff2.bias": CheckpointBinding(f"{p}.norm_feed_forward2.bias", absolute=True),
                "ff2_l1.weight": CheckpointBinding(f"{p}.feed_forward2.linear1.weight", absolute=True),
                "ff2_l2.weight": CheckpointBinding(f"{p}.feed_forward2.linear2.weight", absolute=True),
                "norm_out.weight": CheckpointBinding(f"{p}.norm_out.weight", absolute=True),
                "norm_out.bias": CheckpointBinding(f"{p}.norm_out.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor, keep_conv: Tensor, att_bias: Tensor) -> Tensor:
        T = self.frames
        P = 2 * T - 1

        ff1 = self.ff1_l2(silu(self.ff1_l1(self.norm_ff1(x))))
        x = add(x, mul(ff1, 0.5))

        h = self.norm_attn(x)
        q = reshape(self.linear_q(h), (1, T, _N_HEADS, _D_HEAD))
        k = transpose(reshape(self.linear_k(h), (1, T, _N_HEADS, _D_HEAD)), (0, 2, 1, 3))
        v = transpose(reshape(self.linear_v(h), (1, T, _N_HEADS, _D_HEAD)), (0, 2, 1, 3))

        q_u = transpose(add(q, self.pos_bias_u.value()), (0, 2, 1, 3))
        q_v = transpose(add(q, self.pos_bias_v.value()), (0, 2, 1, 3))
        ac = matmul(q_u, transpose(k, (0, 1, 3, 2)))
        bd_raw = matmul(q_v, getattr(self, self._pos_proj_name).value())
        zero_col = mul(self.slice_zcol(bd_raw), 0.0)
        bd_pad = concat([zero_col, bd_raw], dim=3)
        bd_shift = self.slice_shift(reshape(bd_pad, (1, _N_HEADS, 2 * T, T)))
        bd = self.slice_bd(reshape(bd_shift, (1, _N_HEADS, T, P)))

        scores = add(mul(add(ac, bd), self.scale), att_bias)
        attn = softmax(scores, dim=3)
        att_out = reshape(transpose(matmul(attn, v), (0, 2, 1, 3)), (1, T, _D_MODEL))
        x = add(x, self.linear_out(att_out))

        c = self.pw1(self.norm_conv(x))
        c_l, c_r = chunk(c, 2, dim=2)
        c = mul(c_l, sigmoid(c_r))
        c = mul(transpose(c, (0, 2, 1)), keep_conv)
        c = silu(transpose(self.dwconv(c), (0, 2, 1)))
        x = add(x, self.pw2(c))

        ff2 = self.ff2_l2(silu(self.ff2_l1(self.norm_ff2(x))))
        x = add(x, mul(ff2, 0.5))
        return self.norm_out(x)


class ParakeetJointEncStage(nn.Module):
    def __init__(self, *, bits: int = 8, act_bits: int = 8) -> None:
        self.joint_enc = nn.Linear(_D_MODEL, _PRED_HIDDEN, bias=True, precision=_policy(bits, act_bits))
        self.set_checkpoint_bindings(
            {
                "joint_enc.weight": CheckpointBinding("joint.enc.weight", absolute=True),
                "joint_enc.bias": CheckpointBinding("joint.enc.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        return self.joint_enc(x)


class ParakeetTDTEncoderModel(nn.Module):
    def __init__(self, *, mel_width: int, n_layers: int = 24, bits: int = 8, act_bits: int = 8) -> None:
        _, _, w3 = subsample_widths(mel_width)
        self.sub = ParakeetSubsampleStage(mel_width=mel_width, bits=bits, act_bits=act_bits)
        self.layers = nn.ModuleList(
            [ParakeetConformerLayerStage(layer_idx=i, frames=w3, bits=bits, act_bits=act_bits) for i in range(n_layers)]
        )
        self.joint_enc = ParakeetJointEncStage(bits=bits, act_bits=act_bits)

    @program
    def forward(
        self,
        mel: Tensor,
        keep_mel: Tensor,
        keep_s1: Tensor,
        keep_s2: Tensor,
        keep_s3: Tensor,
        keep_conv: Tensor,
        att_bias: Tensor,
    ) -> dict[str, Tensor]:
        x = self.sub(mel, keep_mel, keep_s1, keep_s2, keep_s3)
        for layer in self.layers:
            x = layer(x, keep_conv, att_bias)
        return {"enc_proj": self.joint_enc(x)}


def build_parakeet_encoder_spec(
    *,
    mel_width: int,
    graph_name: str,
    n_layers: int = 24,
    bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    w1, w2, w3 = subsample_widths(mel_width)
    model = ParakeetTDTEncoderModel(mel_width=mel_width, n_layers=n_layers, bits=bits, act_bits=act_bits)
    definition = define(
        model,
        tir.TensorSpec((1, 128, mel_width), "float16"),
        tir.TensorSpec((1, mel_width, 1), "float16"),
        tir.TensorSpec((1, w1, 1), "float16"),
        tir.TensorSpec((1, w2, 1), "float16"),
        tir.TensorSpec((1, w3, 1), "float16"),
        tir.TensorSpec((1, 1, w3), "float16"),
        tir.TensorSpec((1, 1, w3, w3), "float16"),
    )
    return CraftGraphSpec(
        component="encoder",
        bucket=mel_width,
        name=graph_name,
        weight_group="encoder",
        program=definition.program,
        registry=definition.weight_registry,
        compile_options=default_cpp_v2_build_options(),
    )
