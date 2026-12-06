# Graph Optimization

Optimize after native PyTorch and Craft outputs agree. Preserve values, exported shapes, and runtime contracts; publish any intentional ABI change with its runtime update. Use [Native Craft Backend](craft.md) for graph and weight contracts and [Export Debugging](debugging.md) for correctness failures.

## Fusion and Static Computation

Eliminate redundant concat-consumer pairs when semantics are equivalent:

- `concat -> split`
- `concat -> gather`
- `concat -> chunk`

Still check for elimination when simple shape-only ops appear between them, such as `reshape`, `squeeze`, or `unsqueeze`. Preserve the pattern only when layout, aliasing, or consumer order changes the meaning.

When reviewing ReduceMean or ReduceSum, check whether the pattern is actually a normalization implementation. If so, prefer a compiler-visible norm such as `LayerNorm` or Craft `RMSNorm` (`tiiny_craft.nn`) instead of leaving generic reductions and elementwise ops in the graph.

For MoE blocks, inspect router/expert paths for expert weight normalization, multiplying expert outputs by expert weights, and reducing across selected experts. If the semantics match, fuse the whole pattern into the Craft MoE primitive so the compiler sees the MoE operator directly.

For DiT models, move timestep embedding `sin`/`cos` computation to runtime when practical. Pass the prepared timestep embedding into the graph while keeping heavy Linear/Conv work in the exported graph.

Place qk scale on `query_states` or `key_states` after RoPE embedding instead of placing it between the qk matmul and softmax. Keeping the scale on q/k makes the pattern easier for the compiler to recognize as attention.

## Output Subsets

If runtime uses a deterministic subset of graph output, gather or prune before expensive heads:

- Reranker: gather last-token hidden state before lm_head; prune output head to required class indices.
- Prefill with last logits only: gather `hidden_states[:, -1:, :]` before lm_head.
- Classifier: prune head weights to required classes when class set is fixed.

## NPU Vector Alignment

The XH2 vector units process **64 elements per instruction**. A tensor whose fast axis is
not a multiple of 64 pays for a tail: the toolchain falls back to a slower RVV path to
rearrange or mask the remainder, and the instruction count grows with every slice, concat,
gather or elementwise op touching that axis.

Goal: make the *data layout* 64-aligned **without adding work to the runtime graph**.

### Core Rules

1. **Fix alignment where the tensor is produced, not where it is consumed.**
   Extend the embedding, permute the weights, choose the bucket, or prepare the input on
   the host. The graph should receive something already aligned.
2. **Never add a standalone `Pad` (or `Concat`/`Slice`) purely to align.** Moving bytes to
   make a later op aligned costs more than the tail it removes. Only pad when the padding
   rides along inside a tensor that already has to be built (a weight, a baked constant, a
   host-side buffer).
3. **Prefer compile-time and runtime-side layout** (export-time weight permutation, baked
   constants, host buffers, bucket choice) over in-graph fixups. In-graph fixups run every
   forward; export-time work runs once.
4. **Keep the ABI honest.** When a shape changes because of alignment (a wider `rope_cos`,
   a padded embedding), publish it in `config.json` and update the runtime in the same
   change; never let graph and runtime disagree silently.
5. **Check the instruction mix, not only correctness.** `output.codegen.json` from a
   compile lists the generated kernels: an unexpected RVV/tail kernel is the signal that
   something is misaligned even when the numbers are right.

### Where It Bites

| Case | Misaligned because | Aligned fix (no graph cost) |
|---|---|---|
| Partial rotary (`rotary_dim` 96 of `head_dim` 128) | `Rope` half-rotates the whole last axis, so the naive form needs `slice`+`concat` per q/k per layer | Permute `to_q`/`to_k` weight rows so one full-width `Rope` reproduces the partial rotation; feed cos/sin at `head_dim` with `1`/`0` on the passthrough channels (see [partial RoPE case](#partial-rope-96-of-128-rotation)) |
| Depthwise 1-D/3-D kernels (32x1x3 = 96 weights) | weight element count is not a multiple of the quantiser's group (64) | Widen the kernel to the equivalent dense form, or pad the kernel axis with zero taps **in the weight**, not in the graph |
| Reduction over a ragged length | last vector is partially masked | Pad the *source* dimension (bucket, embedding, buffer) so the reduced axis is a multiple of 64 |
| Binary op on a 96/100-wide tensor | tail masking per op | Reorder/resize the producer's layout (weight rows, embedding width) or split the op so every piece is 64-aligned |
| `chunk`/`split`/`reshape` chains | each becomes a separate rearrange op | Replace with static slices on an already-aligned layout, or drop the split by folding it into weights |

### Padding Budget

Small padding that removes a whole class of tail work is a good trade. Examples that are
worth it: 96 -> 128 on a RoPE angle buffer (32 extra channels, one tensor per request),
a kernel widened by one tap, a bucket rounded up by one tile. Examples that are not:
padding a per-layer activation just so a slice lands on 64, or aligning a tensor that is
read once and never vectorised.

## Verification

- [ ] Lowered IR op census (`<module>.readable.mlir`): no `Split`/`Chunk`/`Pad` introduced for alignment; `Concat`/`Slice`
      counts did not grow.
- [ ] The alignment change is provably value-preserving: compare against the naive
      formulation on small tensors (expect bit-exact) **and** against the native model.
- [ ] `config.json` publishes every shape/layout the runtime has to reproduce.
- [ ] Compiled `output.codegen.json` no longer carries the slow tail kernels for that op.
- [ ] If a weight was permuted, the checkpoint on disk is untouched (apply the permutation
      in `CraftWeightResolver` / `TensorTransform`) so native comparisons stay valid.

Also compare native PyTorch → Craft graph → compiled HMM output across affected buckets and tile boundaries. Check fusion/node counts and compiler instruction mix before claiming a performance improvement; numerical equivalence alone does not show a speedup.

## Worked Cases

Historical measurements and work-directory commands below are recorded evidence, not current benchmark results or maintained validation entry points. Check current source and reproduce measurements for a new change.

Measurements below summarize an earlier DiT exporter case; the same reasoning applies to any exporter targeting XH2.

### Partial RoPE: 96-of-128 rotation

**Symptom.** NPU `Rope` half-rotates the entire last axis, pairing channel `i` with
`i + d/2`. H3 rotates only the leading `rotary_dim = 2 * 3 * rope_freq_dim = 96` channels of
a 128-wide head, so the straightforward graph is

```python
rotated, passthrough = states[..., :96], states[..., 96:]
return torch.cat((self.rope(rotated, cos, sin), passthrough), dim=-1)
```

which costs, per layer and per q/k, a slice, the rope and a `concat` over
`(sequence, heads, head_dim)`. At `sequence = 9088`, `heads = 56`, fp16, the full tensor is
130 MB and the 96-wide slice 98 MB, so the three ops move roughly 450 MB per q/k, i.e.
~45 GB per model evaluation over 50 layers - plus the RVV tail work on the 96-wide rope and
three extra nodes in every layer of the graph (`Slice`, `Rope`, `Concat`).

**Fix (no graph cost).** Permute the head layout so one full-width rope reproduces the
partial rotation, then fold the permutation into `to_q`/`to_k`:

```
[ rotary first half (48) | tail first half (16) | rotary second half (48) | tail second half (16) ]
   128-wide rope pairs (i, i+64) = (rotary_i, rotary_i+48) for i < 48   -> the rotation we want
   tail pairs sit inside the passthrough channels                      -> cos = 1, sin = 0 keeps them
```

* `rope_channel_permutation(head_dim, rotary_dim)` builds the index; `CraftWeightResolver`
  applies a `TensorTransform` that permutes `to_q.weight`/`to_k.weight` rows at weight-binding
  time (`row = head * head_dim + perm[channel]`), leaving the checkpoint untouched.
* Attention is invariant under a permutation applied to q and k alike, so it never has to be
  undone: `v` and `to_out` are untouched.
* cos/sin move from `(S, 96)` to `(S, 128)`, with the passthrough channels set to
  `cos = 1, sin = 0`. Build that on the host (`layout.rope_angles`) - the +32 channels cost
  4 KB per row and remove both the slice and the concat.
* Verified bit-exact against the naive formulation on small tensors (max |delta| = 0.0), and
  end-to-end against the native model on a small packed sequence
  (all 50 layers, S=512): rel 1.7e-05 on video and 4.6e-05 on audio, in line with the 2.3e-05 the un-permuted graph scored.
* The same layout is published as `dit.rope.{rotary_dim, cos_width, cos_layout}` so the
  runtime builds the angles once per request.

**Pitfall.** Mutating checkpoint weights in place breaks native-side comparisons. Apply the
permutation as a non-destructive `TensorTransform` in `CraftWeightResolver` instead.

### Depthwise kernels vs the 64-element quantisation group

**Symptom.** Quantization groups weights in 64-element blocks (`nshare = 64`, not configurable - the
compiler rejects other values). A depthwise transposed conv with `32 x 1 x 3 = 96` weights
cannot be grouped:

```
conv_transpose.py:162  x = x.reshape(-1, group_size)
RuntimeError: shape '[-1, 64]' is invalid for input of size 96
```

**Fix.** Widen the kernel to its equivalent dense form (`32 x 32 x 3 = 3072`, zeros off the
diagonal) so the same arithmetic has a quantisable weight, or pad the kernel axis with zero
taps in `CraftWeightResolver` - both are weight-side, neither adds an op to the graph.

**Pitfall.** Leaving a non-64-aligned depthwise weight unpadded causes weight-group packing to
fail later during compilation with an opaque reshape error.

### `chunk` is not only a tail problem

Generic multi-output `chunk` / `split` ops introduce extra rearrange work and awkward shapes.
Prefer explicit static slices over aligned layouts:

* SwiGLU: `projected[..., :half]` / `projected[..., half:]` with static `half` resolved at graph construction time.
* Segment modulation: static slices over the packed sequence, using the segment table the
  runtime reproduces.

### What was deliberately *not* done

* No `Pad` node was added to align the 96-wide rope or the segment boundaries: the padding is
  carried by the angle buffer and the segment capacities instead.
* No per-layer alignment pass was introduced for `(sequence, hidden)` activations; they are
  already 5376 = 84 x 64 wide.
* Bucket sizes were kept at multiples of 64 so their derived slices land on vector
  boundaries (`5376`, `9088`, `22848`, `39264`).

### Angles are tables, not trigonometry

**Symptom.** The Qwen3-VL vision graph rebuilt its rotary angles on every forward: an outer
product over the position range, a gather on the `(N, 2)` (height, width) ids, and then
`cos`/`sin` over the `(N, head_dim)` result - per call, on the NPU, for every one of the 27
blocks' worth of tokens.

**Fix.** `cos` and `sin` are elementwise, so the two tables can be baked at export time -
one row per grid position per axis, `(max_positions, dim / 2)` - and the graph keeps only
the gathers:

```python
cos = torch.cat([self.rope_cos_table[ids[:, 0]], self.rope_cos_table[ids[:, 1]]], dim=-1)
cos = torch.cat((cos, cos), dim=-1).unsqueeze(0).unsqueeze(0)   # the reference layout
```

The values are bit-identical (checked against the per-call formulation on the real grids),
the ABI does not change, and the graph loses the outer product, the `cos`/`sin`, and the
fp32 round trip per call.

**Rule.** Anything that is a pure function of a *static* table belongs in the export, not in
the graph - the same test as case 1: does the op depend on request data? The gather stays
because the ids do; the trigonometry does not.

**What stayed dynamic.** The interpolated position embedding
(`pos_embed(pos_indices) * pos_weights`) keeps its four gathers, because the weights are the
host's bilinear coefficients for *this* image size. A bucket that is locked to one grid
(a canvas bucket, as in H3's vision encoder) could bake those too, at the cost of the
variable-size path the shared Qwen3-VL Craft vision graph supports.
