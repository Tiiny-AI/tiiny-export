# Vendor report: `xh2.moe_block` M>1 accumulation parity (XH2 / HMCC)

**Status:** diagnosed to generated TE command schedule; no Craft-side knob fixes it. **Reproduces on mainline `tiiny_craft` / HMCC with synthetic weights** (`ops/moe.py` and `backends/mlir/moe.py` are identical to `main` — no Qwen4 PR code required). Prepared for Tiiny compiler/ops vendor.

## 1. Summary

On XH2, the native `xh2.moe_block` op produces a **1-ULP (0.0009765625) row-0 difference** when the same row is evaluated as part of an `M=8` batch instead of `M=1`. Every surrounding operator (`SSFPLinear` W4/W8, FP16 router gate, `xh2.softmax`, shared expert, RMSNorm, HC) is **bitwise exact (0.0)** between M=1 and M=8. Through 40 layers the 1 ULP grows to ~0.28–1.0 logit, flips near-tie argmax decisions, and makes speculative verify diverge from single-token decode.

The cause is visible in HMCC's generated C++: at M=1 the MoE epilogue issues **8 narrow `xh2.tensor_cmd` instructions with `ft_in_d2_w=1, ft_in_d3_h=32`**; at M=8 HMCC fuses those into **1 wide `xh2.tensor_cmd` with `ft_in_d2_w=8`**, changing the K-chunk issue order/accumulation. That fusion is also what gives batched MoE its weight reuse, so avoiding it (unrolling M=1 blocks) recovers parity but loses the performance benefit.

## 2. Op declaration and lowering path

- Public op: `tiiny_export/vendor/tiiny_craft/tiiny_craft/ops/moe.py:18` (`MoeBlock`, frozen dataclass).
- MLIR lowering: `tiiny_export/vendor/tiiny_craft/tiiny_craft/backends/mlir/moe.py:16` (`lower_moe_block`), building `xh2.MoeBlockOp` at lines 97–135.
- Qwen4 usage: `tiiny_export/exporters/llm/qwen4_moe/craft/model.py:842` (`Qwen4MoeSparseMLP`: `self.experts = nn.MoE(2048, 512/1536, 256, k=8, gated=True, activation_type="silu", normalize_routing_weights=True, topk_outside=False, bits=4, bfp="none")`).
- Key op attributes emitted: `bfp=#hmcc<bfp none>`, `moe_hmfp_act_bits=8`, `saturate=true`, `num_block_region=0`, `moe_block_type=#xh2<moe_type normal>`, `normalize_routing_weights=true`, `topk_outside=false`.
- Expert-count metadata emitted by `lower_moe_block:138–149`:
  - `num_tokens=1` → `unique_experts=k (8)`, `total_routes=8`
  - `num_tokens=8` → `unique_experts=256`, `total_routes=64`

## 3. Minimal reproduction and result

**PR-ready parity test:** `tests/test_xh2_moe_m_parity.py` — `test_torch_reference_moe_is_row_independent` (host, passes: `0.0`) and `test_xh2_moe_m1_vs_m8_row0_bitwise_parity` (`@pytest.mark.xfail(strict=True)`, XH2 ASIC: `maxdiff=0.001953125`, `EXACT=False`). Removing `xfail` makes it a direct CI failure on the current toolchain.

**Mainline-only standalone reproducer:** `docs/exporter/repro_moe_m_parity.py` (uses only `tiiny_craft`, `tiiny_ir`, `tiiny_export.exporters.common.craft` from `main`, a synthetic safetensors checkpoint with `H=2048, I=512, E=256, k=8, bits=4`, plus a trivial `add(sparse, hidden)` downstream consumer). Compiled and run on XH2 ASIC: **M=8 row-0 vs M=1 maxdiff `0.001953125` (2 ULP), `exact=False`**. No model exporter or PR branch involved.

**Secondary mainline bug found while isolating:** an `nn.MoE`-only graph with no downstream consumer op (MoE output directly as the graph result) **segfaults HMCC at `--emit-cpp`**; adding `add(sparse, hidden)` makes it compile. Likely the same expert-outlining pass assuming a consumer.

**Qwen4 isolated-layer reproduction (same root cause):**

Isolated exporter for the layer-0 `Qwen4MoeSparseMLP` only (no other layers), compiled with `opt_level=2`, `subgraph_level=0`, `intrinsic_mode=True`, `cache_hmfp=False`, `codegen_backend="cpp-v2"`, `ncore=2`, then loaded on XH2 ASIC with identical FP16 row-0 input and random remaining rows:

| Isolated op (M=1 vs M=8, row 0) | maxdiff |
|---|---|
| `nn.SSFPLinear(2048,512,bits=8)` | 0.0 |
| `nn.SSFPLinear(2048,512,bits=4)` | 0.0 |
| `nn.Linear(2048,256,precision=None)` (router gate) | 0.0 |
| gate + `softmax(dim=-1)` | 0.0 |
| `Qwen4MoeSharedExpert` | 0.0 |
| **`Qwen4MoeSparseMLP` / `nn.MoE` (`xh2.moe_block`)** | **0.0009765625** |

Compile-time paired weight bindings: 1780 source keys; embedded constants 45/45 identical.

## 4. Generated command-level evidence

Comparing `output.cpp.split_cpp/1.cpp` of the isolated MLP block at M=1 vs M=8 (same weights, same `moe_activated_experts` for experts except token count):

- `declaredResourceMask`: `0x10002` (M=1) vs `0x50002` (M=8).
- Total `xh2.tensor_cmd`: `311` (M=1) vs `293` (M=8); `xh2.sync`: `1678` vs `1827`; `xh2_sm2sm`: `559` vs `644`.
- **Smoking gun — MoE epilogue `xh2.tensor_cmd` group:**
  - M=1: 4 loop-wrapped commands (`cmdLogicalIter0..3`, each `< 2`) at `// line: 3978; xh2.tensor_cmd(...)` with `ft_in_d2_w=1 : i64`, `ft_in_d2_stride_in_bytes=0`, `ft_in_d3_h=32`, `ft_out_d2_stride_in_bytes=64`, `kernel_num_no_m1=8`.
  - M=8: replaced by a **single** command at `// line: 3982; xh2.tensor_cmd(...)` with `ft_in_d2_w=8 : i64`, `ft_in_d2_stride_in_bytes=512`, `ft_out_d3_stride_in_bytes=64`, `ft_out_d2_stride_in_bytes=0`, `kernel_num_no_m1=8`.
  - Packed register words for that command:
    - `rs1`: `0x350e581403ca4607` → `0x350e581403d80607` (base addr `248384` → `251904`)
    - `rs2`: `0x800040000000` → `0x8000800040000000`
    - `rs3`: `0x61f0000` → `0x40000061f7000`
    - `rs0`, `rs4`, `rs5` unchanged (`0x1e52000001c900` / `0x1ec0000001c900`, `0x400000000`, `0xe58000000000000`).
  - Followed by `xh2.sync_cmd(indicator_to_sync=7)` and `xh2.vector_mul_cmd` in both cases (M=8 widens `in0_tensor_d3_h=8`, `in0_tensor_d3_stride_in_bytes=256`, `in1_tensor_d3_stride_in_bytes=64`).

Fusing 8 narrow K-chunk TE issues into 1 wide-row issue changes summation order by ~0.5 ULP; that is the entire row-0 divergence.

## 5. Knobs ruled out (all measured on isolated MLP, M=1 vs M=8 row-0)

| Setting / change | Result |
|---|---|
| `opt_level` 0/1/2/3, `subgraph_level` 1/3, `cpp-v1`, `loop_layout=auto` | 1 ULP; same 66 uniform `d2_w=1` vs 52×`d2_w=8` + 8×`d2_w=2` TE command split |
| `enable_xh2_stable_output=True` (BuildOption) | 1 ULP; split unchanged (60 vs 46+8) |
| `--precision-mode=high-precision` (`mlir_compile_extra_args`) | 1 ULP; split unchanged |
| `moe_hmfp_act_bits=16` in `lower_moe_block` | 1 ULP (but M8 MLP 3.06→1.78 ms) |
| `bfp="g32e8"` / `bfp="g32e8s11"` | 1 ULP |
| `moe_device_sharding="er"` | 1 ULP (`tp` aborts in compiler) |
| `normalize_routing_weights=False` / `topk_outside=True` | HMCC segfault / `did not preserve layer slots {'p1'}` |
| Forced `moe_activated_experts` = M=1 metadata (`unique_experts=k, total_routes=k, num_tokens=1`) on M=8 op | 1 ULP |
| Per-row M1 `MoeBlock` calls inside an M=8 graph | 1 ULP (23/45 weight `transform_id`s differ from graph-level M context) |
| Post-export `weights.bin.json` patched to M=1 `transform_id` / `weight_hash` | 1 ULP (row0 still `[271,561,...]` vs `[561,271,...]`) |

## 6. Downstream impact and workaround cost

- Full Qwen4-35B-A3B verify graphs: fused M=2/3/4 `verify` gives single-step hidden RMS diff ~0.694 on norm 175 (~0.4%), ~0.28–1.0 logit output drift, near-tie argmax flips, and incoherent generation over 40+ tokens. Single-step verify time: 53.4 ms (s2), 59.7 ms (s3), 61.9 ms (s4) vs 48.8 ms M1 decode (up to 3.1×/token).
- Exact workaround: unroll canonical M1 stages in one dataflow graph (`tiiny_export/exporters/llm/qwen4_moe/craft/verify_graph.py`) — 0/1780 weight transform diffs, ~0.28-logit residual, coherent text, but only 1.1–1.25× per target token (88.9/126.5/167.7 ms for s2/3/4 vs 48.7 ms M1). With MTP draft at 7.51 ms/call and ~50% acceptance, end-to-end speculative is 10.5 vs 20.4 tok/s plain. Even at 100% acceptance, s4 `167.7 + 4×7.51 = 197.7 ms / 4 = 49.4 ms/tok` ≈ plain 49.1 ms/tok.

## 7. Requested vendor fix

Make `xh2.moe_block` **row-independent in accumulation order for M>1**, i.e. process each row with the exact M=1 K-chunk (`ft_in_d3_h=32`) summation sequence while still sharing/pipelining weight tile loads across rows so batched MoE keeps its throughput advantage. Equivalent alternatives:

1. Expose a compile/primitive option forcing the M=1 TE command sequence per row (e.g. `--moe-stable-output` / `num_block_region` or `moe_hmfp_act_bits`-style attribute).
2. Fix HMCC `--tiling-flow`/`--extract-cmd-for` so that row-axis widening does not change K-chunk ordering or `ping_pang`/SRAM bank assignment for `xh2.moe_block` (same property `SSFPLinear`/`FlashAttention` already satisfy on this chip).
3. Provide an explicit row-loop (`scf.for`) lowering for `MoeBlockOp` with M=1 body and hoisted weight loads.

Acceptance test for any fix: evaluate `Qwen4MoeSparseMLP` layer-0 at M=1 and M=8 on identical row-0 input (and full Qwen4-35B-A3B greedy decode vs `verify_2/3/4` on `Explain in two sentences why the sky is blue.` with `enable_thinking=False`) and require `maxdiff == 0.0` on `topk_indices` and `hidden_nextn`.


## 7b. Can the vendor fix it without losing batched performance?

**Yes — the generated C++ indicates weight traffic is not what the wide command saves.**

Static command counts across all 14 `output.cpp.split_cpp/*.cpp` partitions of the isolated layer-0 MLP:

| Command | M=1 | M=8 |
|---|---|---|
| `xh2.load_cmd` (weight/activation staging) | 99 | 102 |
| `xh2.tensor_cmd` (TE matrix issues) | 93 | 87 |
| `xh2.dma_sm2wb_cmd` | 840 | 840 |
| `xh2.sync_cmd` | 1682 | 1865 |

DDR weight-load count is essentially identical (99 vs 102) and `dma_sm2wb` is identical (840 vs 840); M=8 actually emits ~183 **more** `sync_cmd`. The wide `ft_in_d2_w=8` command does not halve weight loads — it packs 8 rows into one TE issue to get more useful compute per issue (the actual speedup), at the cost of changing K-chunk issue order.

Therefore the recommended vendor fix preserves performance:

1. Keep SM weight tile residency / hoisted `xh2_load_cmd` exactly as today (~100 loads).
2. Emit the **M=1 narrow command sequence** (`ft_in_d2_w=1, ft_in_d3_h=32, kernel_num_no_m1=8`, 8 narrow K-chunk issues) for each row (or row group), reading the **same resident SM weight tile** across those narrow issues.
3. Since MoE is DDR-weight-bandwidth-bound across 256 experts, the extra TE issue count per row is small relative to weight DMA and should be mostly hidden by the existing weight prefetch pipeline.
4. Expose this as a compile option (`--moe-stable-output` / `MoeBlock` attribute) so callers can choose exact M=1-order accumulation with full weight reuse, keeping the current fused wide path for workloads that do not require bitwise parity.

This gives bitwise row independence **and** keeps the batched weight reuse that makes `xh2.moe_block` faster than unrolled M=1 blocks.

## 8. Related public issue (for context)

`Tiiny-AI/tiiny-export#10` reports a near-flat next-token distribution at one step of exported `qwen3_4b` (both prefill and single-token decode), where the HF checkpoint is certain. Not confirmed to be the same root cause, but worth checking whether the same MoE/HMCC layout-sensitive lowering is involved.

## 9. Regeneration commands

```bash
# Compile isolated layer-0 MLP M=1 / M=8 (debug IR + generated C++ in /tmp/cpp_{1,8})
python3 docs/exporter/repro_moe_m_parity.py --model-dir /tmp/moe_repro --output-dir /tmp/moe_repro_out  # mainline-only

# Inspect MoE epilogue command difference
grep -n "line: 3978; xh2.tensor_cmd" /tmp/cpp_1/blocks/*/output.cpp.split_cpp/1.cpp
grep -n "line: 3982; xh2.tensor_cmd" /tmp/cpp_8/blocks/*/output.cpp.split_cpp/1.cpp

# Full Qwen4 exact-vs-fused verify packages used for validation
tiiny-export --model-type qwen4_35b_a3b --model-dir <Qwen4-35B-A3B> --output-name qwen4_exact export
QWEN4_VERIFY_A16=...  # A16 experiment (no parity change)
```
