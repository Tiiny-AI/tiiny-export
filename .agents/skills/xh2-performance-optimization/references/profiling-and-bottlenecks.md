# Top-Down XH2 Optimization and ASIC Benchmarking Protocol

Single-chip XH2 performance workflow using `tiiny_runtime`, `tiiny_example` (`CraftSession` / `HmSession`), and Craft build diagnostics: optimize **Runtime/Host (Stage 1)** and **Computation Graph (Stage 2)** first; move to **Single-Block/Op ASIC Isolation & Codegen Inspection (Stage 3)** only after Stages 1–2 are clean.

## 1. Stage 1 — Runtime & Host Boundary Triage

Measure three scopes on XH2 ASIC with Python `time.perf_counter()` before touching Craft graphs:
- **`Wall` time**: full Python/runtime step (tokenization, image/audio pre/post-processing, mask/RoPE prep, H2D/D2H transfers, and NPU execution).
- **Transfer + setup time**: `set_input` / `set_input_slice` uploads and `output` / `get_output_slice` downloads.
- **NPU execution time (`kernel_seconds`)**: device-only run + sync (`model.run()` + `model.sync()`), already tracked as `session.kernel_seconds` in `HmSession.run_named()`.

Actions:
- **`Wall - kernel_seconds` dominates**:
  - Keep KV caches and recurrent states device-resident across steps (`configure_state`, `share_caches`, `set_runtime_input`) rather than round-tripping through host memory.
  - Use `tiiny_runtime` zero-copy/device-local operations: `zero_input` (fast on-device zero-fill), `copy_input_slice` (D2D), and `set_input_slice` / `get_output_slice` to move only active slices instead of full padded capacity buffers.
  - Hoist static `cos`/`sin` tables, mask construction, and `arange`/`nonzero` prep out of per-step loops.
- **Fragmented launch overhead dominates**: merge tiny adjacent static subgraphs into fewer graph launches per step.
- **Large unavoidable `Gather`/`Scatter`**: benchmark `NPU -> host Gather/Scatter -> NPU` vs on-NPU execution on XH2 ASIC before committing to either boundary.
- Proceed to Stage 2 only once host/copy/launch overhead is no longer hiding the bottleneck.

## 2. Stage 2 — Computation Graph & Static Export Audit

Inspect `<block>.readable.mlir`, `ports.json`, `weights.bin.json`, and `output.codegen.json` statically and apply all applicable graph-level wins first:

### A. Bit-Width & Packing Audit
- Verify *actual compiled* bit-widths in `ports.json` (`inspect_kv_cache_precision`), `weights.bin.json`, and IR—do not trust CLI flags alone.
- Confirm weights are packed SSFP4–8, Linear/Conv inputs are SEFP8 (`A8`), KV caches are HMFP8 (zeroing padded tokens before `pack_hmfp8`), and `FlashAttention` uses 8-bit `q/k/v/p_bits` (`p_bits` maps to backend `s_bits`). Eliminate accidental `A16` or FP16 KV fallbacks ([xh2-precision-tuning](../../xh2-precision-tuning/SKILL.md)).

### B. Graph Fusion, Simplification & Output Pruning
- Replace raw `ReduceMean` + `rsqrt` patterns with native `RMSNorm` / `LayerNorm`.
- Eliminate `concat -> split/gather/chunk` chains (with or without `reshape`/`squeeze`/`unsqueeze` between them).
- Place QK scaling on `query_states`/`key_states` after RoPE (never between `QK^T` and softmax) so compiler attention fusion triggers.
- Prune unused outputs before expensive heads: gather the last valid token before `lm_head` in LLM prefill/rerankers, and prune classifier heads to fixed required classes.
- Bake static trigonometry (`cos`/`sin` tables) into `DerivedConstant` instead of recomputing per forward.

### C. Alignment, RVV Avoidance & Layout Hygiene
- Fix non-64-aligned fast axes at the producer (`TensorTransform` row permutation for partial RoPE, 64-aligned buckets/embeddings, widened/zero-padded depthwise kernels)—never add standalone `Pad`/`Concat`/`Slice`.
- Remove RVV-only ops (`bitwise_*`, `logical_*`, `mod`, `isnan`/`isinf`/`NanToNum`, `CumSum`, `GatherElements`, `ScatterND`, `GridSample`) and SM-resident broadcast binary ops (`lhs.shape != rhs.shape`) from hot loops.
- Keep activations in FP16 or packed 8-bit across layout boundaries—**32-bit transposes are ~8x slower** on XH2. Keep `force_fp32=True` localized inside `LayerNorm`.

### D. SM 4 MiB/Tile, Attention & Dual-Core Tiling
- When activations strain the **4 MiB/tile** SM budget (VAE, high-res DiT, long audio), tile at runtime or use `graph.loop` + `graph.buffer` reuse (`capacity` aligned to multiples of 64 and window size).
- Verify dynamic capacity bounds (`active_tokens` loops, `valid_q_length`/`valid_kv_length`) actually skip inactive tiles instead of computing full bucket capacity and masking at the end.
- For dual-core static DiT attention, call `preferred_static_attention_config()` (`common/craft/dynamic.py`), which picks `tiles=(512, 512), head_tile=4` with 1D `(1, 1, 1, K)` mask (`heads >= 8` ensures `local_heads >= 4` per core and `head_dim % 32 == 0`).

## 3. Stage 3 — Single-Block / Single-Op ASIC Isolation & Low-Level Codegen Inspection (Final Stage)

Enter Stage 3 **only after Stage 1 and Stage 2 are clean**, when NPU `kernel_seconds` still exceeds target:
- **Ablate by block / operator on ASIC**: export suspect stages, single blocks, or minimal single-op `.hmm` graphs and time them directly via `tiiny_runtime.load(...)` (`model.run()` + `model.sync()`) to locate which block dominates `kernel_seconds`.
- **Inspect low-level compiler artifacts**:
  - Check `output.codegen.json` for residual RVV/tail kernels (which also stall VP via `VP_RVV_LOCK`).
  - Check `compiled/blocks/*/block.mlir` and `build.log` for redundant `TransLayout` chains, TE non-64/32 alignment inefficiencies, or dual-core `ncore=2` sharding imbalance.

## 4. Controlled ASIC Before/After Acceptance Protocol

1. **Hold all variables fixed**: same XH2 device, same input tensor/prompt/seed, same bucket, and same host timing harness.
2. **Warm-up and repeated sampling**:
   - Run at least 1 warm-up execution (unmeasured) before timing.
   - Run **5+ formal measurements** for `Wall` and `kernel_seconds`. For sub-2ms blocks/ops, time a tight loop of `N` consecutive `model.run()` + `model.sync()` iterations (e.g., `N=50..200`) and divide by `N` to amortize Python dispatch overhead.
3. **Report complete statistics**:
   - Compute speedup as `(baseline_median - optimized_median) / baseline_median * 100%`.
   - Report median, mean, min, max, and spread; if variance exceeds **5%**, inspect machine load or background jobs before trusting the delta.
   - Report both `Wall` and `kernel_seconds` deltas; if they disagree, explain whether host overhead or transfers masked the kernel gain.
4. **Confirm no silent numerical regression**: re-run golden accuracy comparison and `abs(x) >= 65504` saturation checks on XH2 ASIC after every optimization.
