"""Block verification in target arithmetic order and repair of packed global values."""

from tiiny_craft import (
    CheckpointBinding,
    DynamicSlice,
    SSFPLinear,
    Tensor,
    TensorTransform,
    add,
    argmax,
    concat,
    mul,
    nn,
    reshape,
    sigmoid,
    tanh,
    topk,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights import SSFPLinearWeights
from tiiny_export.exporters.common.craft import CachePorts

from .model import AttentionCore, DecoderLayer, FeedForward, Head, Projections, UnitNorm


def offset(model, *names):
    model.set_checkpoint_bindings(
        {f"{name}.weight": CheckpointBinding(f"{name}.weight", (TensorTransform.add(1),)) for name in names}
    )


class Project(nn.Model):
    """Project all rows together, then consume them in position order."""

    def __init__(self, cfg, index, prec):
        self.first = index == 0
        if self.first:
            self.embed_norm = UnitNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Projections(cfg, prec.attention_weights)
        offset(self, "input_layernorm")

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.first:
            hidden = self.embed_norm(hidden)
        x = self.input_layernorm(hidden)
        a = self.self_attn
        return hidden, a.q_proj(x), a.k_proj(x), a.v_proj(x), a.gate_proj(x)


class Attend(nn.Model):
    def __init__(self, cfg, local, ctx, prec, j):
        self.self_attn = AttentionCore(cfg, local, 1, ctx, prec)
        self.take = Slice(1, j, j + 1)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.post_norm_eps)
        offset(self, "post_attention_layernorm")

    def row(self, h, q, k, v, gate, p, c, mask, ports):
        att = self.self_attn.attend(self.take(q), self.take(k), self.take(v), self.take(gate), p, c, mask, ports)
        return add(self.take(h), self.post_attention_layernorm(att))


class GlobalRow(Attend):
    def forward(
        self, h: Tensor, q: Tensor, k: Tensor, v: Tensor, gate: Tensor, p: Tensor, c: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        return self.row(h, q, k, v, gate, p, c, None, ports)


class LocalRow(Attend):
    def forward(
        self,
        h: Tensor,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        gate: Tensor,
        p: Tensor,
        c: Tensor,
        mask: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        return self.row(h, q, k, v, gate, p, c, mask, ports)


class Finish(nn.Model):
    def __init__(self, cfg, prec):
        self.pre_feedforward_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.post_norm_eps)
        self.mlp = FeedForward(cfg, prec.ffn_weights)
        offset(self, "pre_feedforward_layernorm", "post_feedforward_layernorm")

    def mlp_step(self, values):
        h = concat(values, dim=1)
        return add(h, self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h))))


class Finish2(Finish):
    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return self.mlp_step((a, b))


class Finish4(Finish):
    def forward(self, a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
        return self.mlp_step((a, b, c, d))


class Finish3(Finish):
    def forward(self, a: Tensor, b: Tensor, c: Tensor) -> Tensor:
        return self.mlp_step((a, b, c))


class Finish6(Finish):
    def forward(self, a: Tensor, b: Tensor, c: Tensor, d: Tensor, e: Tensor, f: Tensor) -> Tensor:
        return self.mlp_step((a, b, c, d, e, f))


class Finish8(Finish):
    def forward(self, a: Tensor, b: Tensor, c: Tensor, d: Tensor, e: Tensor, f: Tensor, g: Tensor, i: Tensor) -> Tensor:
        return self.mlp_step((a, b, c, d, e, f, g, i))


FINISH = {2: Finish2, 3: Finish3, 4: Finish4, 6: Finish6, 8: Finish8}


class MaskedLocal(DecoderLayer):
    """Mask future values before the quantized probability/value product.

    Even a zero attention probability can change earlier rows when a future
    value changes the common exponent of its group.
    """

    def __init__(self, cfg, index, seq, context, precision):
        super().__init__(cfg, index, seq, context, precision)
        self.crop = Slice(2, 0, cfg.sliding_window)
        self.prob_rows = tuple(Slice(2, j, j + 1) for j in range(seq))
        self.valid_rows = tuple(Slice(1, j, j + 1) for j in range(seq))

    def forward(
        self, h: Tensor, p: Tensor, length: Tensor, valid: Tensor, mask: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        if self.first:
            h = self.embed_norm(h)
        a = self.self_attn
        x = self.input_layernorm(h)
        cfg, s, d = a.cfg, a.seq, a.cfg.head_dim
        q = mul(a.qk_norm(reshape(a.q_proj(x), (1, s, cfg.num_attention_heads, d))), cfg.qk_scale_factor)
        k = a.qk_norm(reshape(a.k_proj(x), (1, s, cfg.num_key_value_heads, d)))
        v = reshape(a.v_proj(x), (1, s, cfg.num_key_value_heads, d))
        q, k, v = (transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        cos = reshape(a.slice_cos(a.cos.value(), p), (1, 1, s, d))
        sin = reshape(a.slice_sin(a.sin.value(), p), (1, 1, s, d))
        q, k = a.rope(q, cos, sin), a.rope(k, cos, sin)
        # Only for positions p + s <= 2048. The runtime enforces this bound.
        keys = self.crop(a.cache(k, ports.key, valid_length=p, current_length=length))
        vals = self.crop(a.cache(v, ports.value, valid_length=p, current_length=length))
        scores = a.qk(mul(q, d**-0.5), transpose(keys, (0, 1, 3, 2)))
        probs = a.softmax(a.masked(scores, mask))
        rows = []
        for j in range(s):
            prob = self.prob_rows[j](probs)
            clean = mul(vals, self.valid_rows[j](valid))
            rows.append(reshape(a.pv(prob, clean), (1, 1, a.channels)))
        att = a.o_proj(mul(concat(tuple(rows), dim=1), sigmoid(a.gate_proj(x))))
        h = add(h, self.post_attention_layernorm(att))
        return add(h, self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h))))


class PairHead(Head):
    def forward(self, hidden: Tensor) -> Tensor:
        scores = self.lm_head(self.norm(hidden))
        if self.argmax_only:
            return argmax(scores, dim=-1, keepdim=False)
        return mul(tanh(mul(scores, self.factor)), self.cap)


class BlockHead(Head):
    """Reproduce the two 3328-channel partial sums used by the one-token head."""

    def __init__(self, cfg, bits, width, *, argmax_only: bool = False):
        super().__init__(cfg, bits, argmax_only=argmax_only)
        if cfg.hidden_size % 128:
            raise ValueError("The split output head needs two 64-aligned halves")
        half = cfg.hidden_size // 2
        groups = half // 64
        self.partial = SSFPLinear(half, cfg.vocab_size, bits)
        self.weight_slices = tuple(Slice(0, groups * i, groups * (i + 1)) for i in range(2))
        self.channels = tuple(Slice(2, half * i, half * (i + 1)) for i in range(2))
        self.extend = width in (3, 6)
        if self.extend:
            self.duplicates = Slice(1, 0, width // 3)
            self.rows = Slice(1, 0, width)

    def forward(self, h: Tensor) -> Tensor:
        # Widths three and six must use the same reduction as four and eight.
        if self.extend:
            h = concat((h, self.duplicates(h)), dim=1)
        x = self.norm(h)
        mantissa, scale = self.lm_head.weight.value()
        sums = []
        for channels, take in zip(self.channels, self.weight_slices, strict=True):
            weights = SSFPLinearWeights(take(mantissa), take(scale), None)
            sums.append(self.partial(channels(x), weights))
        raw = add(*sums)
        if self.argmax_only:
            tokens = argmax(raw, dim=-1, keepdim=False)
            return self.rows(tokens) if self.extend else tokens
        scores = mul(tanh(mul(raw, self.factor)), self.cap)
        return self.rows(scores) if self.extend else scores


class Repair(nn.Model):
    """Replay one confirmed global V row. Keys are private scratch."""

    def __init__(self, cfg, ctx, prec):
        core = AttentionCore(cfg, False, 1, ctx, prec)
        self.cache = core.cache
        self.attn = core.attn
        self.take = DynamicSlice(1, 1)

    def forward(
        self, q: Tensor, k: Tensor, v: Tensor, past: Tensor, current: Tensor, idx: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        keys = self.cache(k, ports.key, valid_length=past, current_length=current)
        row = self.take(v, idx)
        vals = self.cache(reshape(row, (1, 2, 1, 128)), ports.value, valid_length=past, current_length=current)
        return self.attn(q, keys, vals, past_seq_length=past, current_input_length=current)


class Winner(nn.Model):
    def forward(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        return topk(logits, k=4, dim=-1, algorithm="xh2_vp")


class Shortlist(nn.Model):
    def __init__(self, cfg, indices):
        self.proposal_head = nn.Linear(cfg.hidden_size, len(indices), bias=False, bits=4)
        take = TensorTransform.take(axis=0, indices=indices)
        self.set_checkpoint_bindings(
            {"proposal_head.weight": CheckpointBinding("lm_head.weight", (take,), absolute=True)}
        )

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        return topk(self.proposal_head(hidden), k=16, dim=-1, algorithm="xh2_vp")
