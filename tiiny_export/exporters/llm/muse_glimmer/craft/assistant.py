"""DFlash-2 proposal network with a 176-token feature history and a 16-token block."""

import json

from tiiny_craft import GroupMatMul, RoPE, Tensor, add, concat, mul, nn, reshape, silu, softmax, transpose
from tiiny_craft.ops.tensor import Slice

from ..specs import TAPS


WIDTH = 16
CONTEXT = 176
H = 6656
D = 128
G = H // 16
KV = 8
Q = 32
N = CONTEXT + WIDTH


def validate_assistant(root):
    config = json.loads((root / "config.json").read_text())
    expected = dict(
        architectures=["DFlash2DraftModel"],
        num_hidden_layers=5,
        num_target_layers=52,
        num_attention_heads=Q,
        num_key_value_heads=KV,
        head_dim=D,
        hidden_size=H,
        intermediate_size=19968,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        is_causal=False,
        vocab_size=202048,
        attention_bias=False,
    )
    draft = dict(
        block_size=WIDTH,
        mask_token_id=201818,
        target_layer_ids=list(TAPS),
        conv_kernel_size=2,
        conv_group_size=16,
        selector_top_k=16,
        selector_rank=256,
    )
    for section, fields in (
        (config, expected),
        (config.get("dflash_config", {}), draft),
        (config.get("rope_parameters", {}), dict(rope_theta=500000, rope_type="default")),
    ):
        for key, value in fields.items():
            if section.get(key) != value:
                raise ValueError(f"Incompatible Muse DFlash-2 assistant {key}, expected {value}")
    if "quantization_config" in config:
        raise ValueError("Expected the BF16 DFlash-2 checkpoint")


def lin(k, n, bits=4):
    return nn.Linear(k, n, bias=False, bits=bits)


def norm(n):
    return nn.RMSNorm(n, eps=1e-5)


class Features(nn.Model):
    def __init__(self):
        self.fc = lin(5 * H, H)
        self.hidden_norm = norm(H)

    def forward(self, taps: Tensor) -> Tensor:
        return self.hidden_norm(self.fc(taps))


class Tail(nn.Module):
    def __init__(self):
        self.base_kernel = nn.Parameter((2, 2, H))
        self.fixed = tuple(Slice(1, i, i + 1) for i in range(4))
        self.delta = tuple(Slice(2, i * G, (i + 1) * G) for i in range(4))
        self.first = Slice(1, 0, 1)
        self.tail = Slice(1, 1, WIDTH)
        self.prev = Slice(1, 0, WIDTH - 1)

    def apply_taps(self, x, kernel, side):
        base = reshape(self.base_kernel.value(), (1, 4, H))

        def weight(index):
            ix = side * 2 + index
            fixed = reshape(self.fixed[ix](base), (1, 1, G, 16))
            delta = reshape(self.delta[ix](kernel), (1, WIDTH, G, 1))
            return reshape(add(fixed, delta), (1, WIDTH, H))

        direct = mul(x, weight(0))
        lagged = mul(self.prev(x), self.tail(weight(1)))
        return concat((self.first(direct), add(self.tail(direct), lagged)), dim=1)


class Mixing(Tail):
    def __init__(self):
        super().__init__()
        self.kernel_projection = lin(H, 4 * G, 8)


class Attention(nn.Module):
    def __init__(self):
        self.q_proj = lin(H, Q * D)
        self.k_proj = lin(H, KV * D)
        self.v_proj = lin(H, KV * D)
        self.o_proj = lin(Q * D, H)
        self.q_norm = norm(D)
        self.k_norm = norm(D)
        self.rope = RoPE()
        self.qk = GroupMatMul(Q // KV)
        self.pv = GroupMatMul(Q // KV)
        self.last = Slice(2, CONTEXT, N)

    def forward(self, x, context, cos, sin, mask):
        inputs = concat((context, x), dim=1)
        q = transpose(self.q_norm(reshape(self.q_proj(x), (1, WIDTH, Q, D))), (0, 2, 1, 3))
        k = transpose(self.k_norm(reshape(self.k_proj(inputs), (1, N, KV, D))), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(inputs), (1, N, KV, D)), (0, 2, 1, 3))
        q = self.rope(q, self.last(cos), self.last(sin))
        k = self.rope(k, cos, sin)
        dot = self.qk(q, transpose(k, (0, 1, 3, 2)))
        probs = softmax(add(mul(dot, D**-0.5), mask), dim=-1)
        mixed = transpose(self.pv(probs, v), (0, 2, 1, 3))
        return self.o_proj(reshape(mixed, (1, WIDTH, Q * D)))


class Dense(nn.Module):
    def __init__(self):
        self.gate_proj = lin(H, 19968)
        self.up_proj = lin(H, 19968)
        self.down_proj = lin(19968, H)

    def forward(self, x):
        return self.down_proj(mul(silu(self.gate_proj(x)), self.up_proj(x)))


class PreAttn(nn.Model):
    def __init__(self):
        self.input_layernorm = norm(H)
        self.attention_conv = Mixing()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        y = self.input_layernorm(x)
        p = self.attention_conv.kernel_projection(y)
        return self.attention_conv.apply_taps(y, p, 0), p


class PreFF(nn.Model):
    def __init__(self):
        self.post_attention_layernorm = norm(H)
        self.mlp_conv = Mixing()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        y = self.post_attention_layernorm(x)
        p = self.mlp_conv.kernel_projection(y)
        return self.mlp_conv.apply_taps(y, p, 0), p


class AttentionOut(nn.Model):
    def __init__(self):
        self.self_attn = Attention()
        self.attention_conv = Tail()

    def forward(
        self, x: Tensor, y: Tensor, p: Tensor, context: Tensor, cos: Tensor, sin: Tensor, mask: Tensor
    ) -> Tensor:
        out = self.self_attn(y, context, cos, sin, mask)
        return add(x, self.attention_conv.apply_taps(out, p, 1))


class FFOut(nn.Model):
    def __init__(self):
        self.mlp = Dense()
        self.mlp_conv = Tail()

    def forward(self, x: Tensor, y: Tensor, p: Tensor) -> Tensor:
        out = self.mlp(y)
        return add(x, self.mlp_conv.apply_taps(out, p, 1))


class Final(nn.Model):
    def __init__(self):
        self.norm = norm(H)
        self.rows = Slice(1, 1, 8)

    def forward(self, x: Tensor) -> Tensor:
        # At most seven guesses are consumed by the width-eight verifier.
        return self.norm(self.rows(x))


class Selector(nn.Model):
    def __init__(self):
        self.hidden_projection = lin(H, 256, 8)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.hidden_projection(hidden)
