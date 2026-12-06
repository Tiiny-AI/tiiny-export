"""MLIR implementations for flash_attention operator declarations."""

from __future__ import annotations

from math import sqrt

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmcc, hmir, xh2
from mlir_hmcc.target import init_xh2
from mlir_hmcc.tensor import TensorInfoAttr

from ...ir.tensor import f16_shape, shape_of
from ...ops._lut import _softmax_exp_table
from ...ops.binary import _scalar


def _pack_cache(value: ir.Value, bits: int, axis: int) -> ir.Value:
    output = ir.RankedTensorType.get(
        f16_shape(value), ir.IntegerType.get_signed(bits), TensorInfoAttr.get(hmcc.Pack.G32E8)
    )
    return xh2.BfpCastOp(output, value, bfp=hmcc.Pack.G32E8, axis=axis).result


def _wide_static_attention(self, query: ir.Value, key: ir.Value, value: ir.Value, mask: ir.Value | None) -> ir.Value:
    from ...ir.tensor import transpose
    from ...ops.attention_aux import MaskedAdd
    from ...ops.matmul import matmul
    from ...ops.softmax import softmax
    from ...ops.tensor import concat, slice_tensor
    from ...weights.precision import HMFP

    # Wide heads overflow the online TE weight macro budget. Column partitions
    # preserve each dot product and the single softmax over the complete key axis.
    transposed = transpose(key, (0, 1, 3, 2))
    scores = concat(
        [
            matmul(query, slice_tensor(transposed, -1, start, start + 64), precision=HMFP(self.q_bits, self.k_bits))
            for start in range(0, f16_shape(key)[2], 64)
        ],
        dim=-1,
    )
    if mask is not None:
        scores = MaskedAdd()(scores, mask)
    probabilities = softmax(scores, dim=-1)
    return concat(
        [
            matmul(probabilities, slice_tensor(value, -1, start, start + 64), precision=HMFP(self.p_bits, self.v_bits))
            for start in range(0, f16_shape(value)[3], 64)
        ],
        dim=-1,
    )


def lower_flash_attention(
    self,
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    *,
    past_seq_length: ir.Value | None = None,
    current_input_length: ir.Value | None = None,
    mask: ir.Value | None = None,
    bias: ir.Value | None = None,
    sink: ir.Value | None = None,
    requested_p: ir.Value | None = None,
) -> ir.Value:
    q = f16_shape(query)
    packed = (
        isinstance(key.type, ir.RankedTensorType)
        and key.type.element_type == ir.IntegerType.get_signed(8)
        and key.type.encoding == TensorInfoAttr.get(hmcc.Pack.G32E8)
    )
    if packed:
        if (
            not isinstance(value.type, ir.RankedTensorType)
            or value.type.element_type != key.type.element_type
            or value.type.encoding != key.type.encoding
            or not self.is_causal
            or self.sliding_window
            or self.k_bits != 8
            or self.v_bits != 8
        ):
            raise ValueError("packed FlashAttention requires 8-bit HMFP8 K/V and causal attention without sliding")
        k, v = tuple(key.type.shape), tuple(value.type.shape)
    else:
        k, v = f16_shape(key), f16_shape(value)

    if any(len(s) != 4 for s in (q, k, v)):
        raise ValueError("FlashAttention requires rank-4 BHSD Q/K/V")
    kv = self.num_heads if self.num_kv_heads is None else self.num_kv_heads
    if q[1] != self.num_heads or k[1] != kv or k[:3] != v[:3] or q[0] != k[0] or q[3] != k[3]:
        raise ValueError("Q/K/V shapes must match declared heads, batch and Q/K head dimension")
    has_lengths = past_seq_length is not None or current_input_length is not None
    explicit_tiles = self.query_tile_size is not None or self.kv_tile_size is not None
    if explicit_tiles and has_lengths:
        raise ValueError("explicit tile sizes require static attention without cache lengths")
    masked_static = not self.is_causal and mask is not None and has_lengths
    dynamic = self.is_causal or (has_lengths and not masked_static)
    window = max(self.sliding_window or 0, 0)
    if dynamic or masked_static:
        for length in (past_seq_length, current_input_length):
            if length is None or shape_of(length) != (1,) or length.type.element_type != ir.IntegerType.get_signed(32):
                raise ValueError("dynamic attention requires both past/current INT32 lengths of shape [1]")
        if q[0] != 1 or q[3] % 64 or v[3] % 64:
            raise ValueError("dynamic attention requires batch=1 and head dimensions divisible by 64")
        if dynamic and mask is not None:
            raise NotImplementedError("dynamic attention does not accept an additional mask")
        if sink is not None:
            sink_shape = f16_shape(sink)
            if len(sink_shape) != 4 or sink_shape[0] != q[0] or sink_shape[1] != q[1] or sink_shape[3] != 1:
                raise ValueError("attention sink must be FP16 [B,Hq,Sq_or_1,1]")
            if sink_shape[2] not in (1, q[2]):
                raise ValueError("attention sink sequence dimension must be 1 or query length")
        if window and k[2] != ((window + q[2] - 1 + 15) // 16) * 16:
            raise ValueError("K/V capacity must equal ceil((window + query_length - 1)/16)*16")
    if not dynamic:
        if k != v:
            raise ValueError("static FlashAttention requires equal K/V shapes")
        if window:
            raise ValueError("static FlashAttention does not support sliding_window")
        if mask is not None:
            m = f16_shape(mask)
            target = (q[0], q[1], q[2], k[2])
            if len(m) != 4 or any(a not in (1, b) for a, b in zip(m, target)):
                raise ValueError("static attention mask must broadcast to [B,Hq,Sq,Sk]")
    if bias is not None:
        if self.is_causal or has_lengths or self.sparse_mode is not None or sink is not None:
            raise ValueError("finite bias requires static dense attention without lengths or sinks")
        b = f16_shape(bias)
        target = (q[0], q[1], q[2], k[2])
        if len(b) != 4 or any(a not in (1, size) for a, size in zip(b, target)):
            raise ValueError("attention bias must broadcast to [B,Hq,Sq,Sk]")
        from ...ops.binary import add, mul

        # Native static attention adds its visibility mask twice. Compensate
        # only the finite bias, keeping masked-sentinel saturation intact.
        half_bias = mul(bias, 0.5)
        mask = half_bias if mask is None else add(mask, half_bias)
    init_xh2()
    scale = 1 / sqrt(q[3]) if self.scale is None else self.scale
    if scale != 1:
        query = hmir.BinaryOp(query.type, query, _scalar(scale, query), hmir.BinaryType.Mul, saturate=False).result
    if self.sparse_mode is not None:
        if has_lengths or sink is not None or q != k or k != v or q[0] != 1 or q[3] % 64:
            raise ValueError("sparse attention requires identical Q/K/V [1,H,S,D] without cache lengths or sinks")
        prefix = self.sparse_prefix_length
        if not 0 <= prefix < q[2]:
            raise ValueError("sparse prefix must leave a nonempty video suffix")
        if mask is not None and f16_shape(mask) != (1, 1, 1, q[2]):
            raise ValueError("sparse attention mask must be [1,1,1,S]")
        if (requested_p is None or shape_of(requested_p) != (1,)
                or not isinstance(requested_p.type.element_type, (ir.F16Type, ir.F32Type))):
            raise ValueError("dynamic sparse attention requires FP16/FP32 requested_p[1]")
        qb, kb = self.sparse_query_block_size, self.sparse_kv_block_size
        if max((q[2] - prefix + qb - 1) // qb, (q[2] - prefix + kb - 1) // kb) > 2048:
            raise ValueError("sparse attention supports at most 2048 routing blocks per axis")
        i64 = ir.IntegerType.get_signless(64)
        attrs = {name: ir.IntegerAttr.get(i64, value) for name, value in (
            ("prefix_length", prefix), ("query_block_size", qb), ("kv_block_size", kb),
        )}
        attrs["top_p"] = ir.FloatAttr.get(ir.F64Type.get(), 1.0)
        return xh2.DynamicGroupedQAttentionOp(
            output=query.type, q=query, k=key, v=value, table=_softmax_exp_table(self.softmax_exp_scale), sparse_k=requested_p,
            attention_mask=mask, grouped_q_topk=ir.DictAttr.get(attrs),
            runtime_keep=False, runtime_top_p=True,
            query_length_tile_size=qb, q_bits=self.q_bits, k_bits=self.k_bits, v_bits=self.v_bits, s_bits=self.p_bits,
        ).output
    if requested_p is not None:
        raise ValueError("requested_p requires grouped_q_topp attention")
    if not dynamic and not masked_static and q[3] > 512 and q[1] == k[1] and q[3] % 64 == 0 and k[2] % 64 == 0:
        if explicit_tiles:
            raise ValueError("wide static attention does not support explicit tile sizes")
        return _wide_static_attention(self, query, key, value, mask)
    full_valid = dynamic and not self.is_causal
    if full_valid and sink is not None:
        raise ValueError("attention sink is incompatible with full_valid_kv")
    if full_valid:
        key = _pack_cache(key, self.k_bits, 3)
        value = _pack_cache(value, self.v_bits, 2)
    output = ir.RankedTensorType.get((*q[:3], v[3]), ir.F16Type.get())
    return xh2.AttentionOp(
        output=output,
        q=query,
        k=key,
        v=value,
        table=_softmax_exp_table(self.softmax_exp_scale),
        old_cache_length=past_seq_length,
        new_cache_length=current_input_length,
        attention_mask=mask,
        sink=sink,
        is_kv_in_gm=True,
        bfp=hmcc.Pack.G32E8,
        flash=True,
        full_valid_kv=full_valid,
        kv_length_tile_size=(self.kv_tile_size or (64 if k[2] < 512 else 512)) if not dynamic else
                           min(512, ((k[2] + 63) // 64) * 64),
        query_length_tile_size=(self.query_tile_size or (64 if k[2] < 512 else 512)) if not dynamic else 256,
        max_attention_length=window,
        is_kcache_context_contiguous=False,
        is_static_attention=not dynamic,
        q_bits=self.q_bits,
        k_bits=self.k_bits,
        v_bits=self.v_bits,
        s_bits=self.p_bits,
    ).output
