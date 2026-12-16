# Verification Ladder: `craft.Session` -> Direct XH2 ASIC (Skip Slow ISIM)

## 1. Check XH2 ASIC Availability First

Before considering any simulator run, check whether an XH2 ASIC device is present locally (or ask the user for the remote ASIC host if developing off-device):

```bash
ls -la /dev/xh2a_ipu* && hm_smi
```

- Also check `tiiny_runtime.is_device_present()` when running inside the runtime environment.
- On shared machines, avoid disrupting other running XH2 device jobs.

## 2. Tier 1 — `craft.Session` (CPU/CUDA Reference, Seconds)

Run `craft.Session` first to catch Python/graph bugs before compiling:
- Verifies graph topology, tensor shapes, `CraftWeightResolver` transforms, RoPE layout, and additive masks against the HuggingFace / PyTorch reference.
- **What Tier 1 does NOT cover**: SSFP4–8 / SEFP8 / HMFP8 quantization rounding, hardware tile/SM layout constraints, and in-place host writeback on stateful `KVCache`, `Mamba1SelectiveScan`, `Mamba2ChunkScan`, or `GDRChunkScan` (known host-interpreter limitation).

## 3. Tier 2 — Direct XH2 ASIC Verification (Default for Compiled HMMs)

Once Tier 1 passes (or when iterating on a compiled op/block/model), verify directly on XH2 ASIC:

1. **Full exported package**: run via `tiiny_runtime` (`tiiny_runtime.load` + `WeightPackage`) or `tiiny_example` (`CraftSession` / model demo) against the same prompt, seed, and bucket.
2. **Single-op / single-block compiled HMM** (e.g., when iterating on a Craft operator or lowering):
   - Export the minimal `.hmm` and run it directly on XH2 ASIC via `tiiny_runtime.load(...)` (`model.run()` + `model.sync()`).
3. **Compare against HF/PyTorch golden**:
   - Always assert numerical output against PyTorch/HF golden tensors or downstream task metrics on ASIC.
4. **Measuring ASIC latency**: follow the top-down timing and median benchmarking protocol in [xh2-performance-optimization](../../xh2-performance-optimization/SKILL.md).

## 4. Tier 3 — When ISIM Is Permitted (Strict Gate)

Do **not** invoke ISIM for routine operator testing, numerical comparisons, or model validation. ISIM is permitted only when **one** of these holds:
1. **No XH2 ASIC exists** (neither local `/dev/xh2a_ipu*` nor a user-accessible ASIC host), **or**
2. **Real ASIC fails with a hardware hang, timeout, or silent memory corruption** that cannot be diagnosed from `latest/status.json`, `<block>.readable.mlir`, `output.codegen.json`, or `craft.Session` — requiring simulator macro logs, RV trace, memory watchpoints, or GDB attach.

Even when Tier 3 is justified, **shrink the reproducer to a single operator or single block first** before running ISIM.
