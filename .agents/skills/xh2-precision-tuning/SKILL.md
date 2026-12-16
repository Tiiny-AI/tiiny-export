---
name: xh2-precision-tuning
description: XH2 quantization precision debugging and numerical stabilization without blanket 16-bit fallbacks. Use when diagnosing quantization accuracy drops, FP16 overflow/underflow, outlier channels in SEFP8/HMFP8/SSFP, or before changing WeightQuantization, ActivationQuantization(bits=16), HMFP(...), precision=None, or KV cache precision.
---

# XH2 Precision Tuning

Low-bit execution is the default on XH2. Most numerical regressions after export come from either a graph/binding bug or an isolated dynamic-range outlier that can be eliminated at **zero graph cost**—not from needing 16-bit compute everywhere.

## Hard Policy: No Blanket 16-Bit Fallback

- **Default contract**: SSFP4 weights (or the model's locked W4/W8 default per `exporter-porting-style` R6), **SEFP8 (`activation_bits=8`)** Linear/Conv inputs, **8-bit Q/K/V/P** `FlashAttention`, and **HMFP8** KV cache where supported.
- **FORBIDDEN**: Blanket-escalating a whole backbone, tower, attention stack, or KV cache to `ActivationQuantization(bits=16)` (`A16`), `HMFP(16, 16)`, `precision=None`, or FP16 KV cache merely because an intermediate tensor shows a minor cosine/L2 delta against BF16/FP32.
- **Why**: 16-bit operands halve effective TE throughput, double memory/KV bandwidth, break W4/W8/HMFP8 density, and can push ops into slower layout or RVV paths—often for zero real task-quality gain.

## Mandatory 5-Stage Precision Resolution Ladder

Follow these five stages **in order**. Do not jump to Stage 5 without exhausting Stages 1–4.

1. **Stage 1 — Rule Out Graph & Binding Bugs First (Never mask bugs with 16-bit)**
   - Verify RoPE `inv_freq` is computed in FP32 (never upcast from rounded FP16), additive masks use `0` / `finfo.min` (never `0/1`), `past_seq_length` / `current_input_length` conventions match, norm `eps` matches checkpoint, and `TensorTransform` transpose/orientation is exact.
   - Verify padded/invalid tokens are zeroed before `pack_hmfp8` so garbage does not skew shared `G32E8` exponents.
   - Because most XH2 ops default to `SATURATE` (`±65504`), check saturation hits (`abs(x) >= 65504`) rather than relying only on `Inf`/`NaN` checks when diagnosing FP16 overflow.
2. **Stage 2 — Measure Real End-to-End Task Quality on XH2 ASIC**
   - Judge quality by real downstream task metrics (token parity / perplexity / coherence, image fidelity, audio waveform / MOS, retrieval score) on **XH2 ASIC** (see [export-debugging](../export-debugging/SKILL.md)), not raw single-layer intermediate L2 diffs vs BF16/FP32.
   - Do not escalate precision to chase cosmetically small intermediate deltas that do not degrade final task quality.
3. **Stage 3 — Apply Zero-Graph-Cost XH2 Numerical Remedies**
   - **Reciprocal Q/K rotary-pair power-of-two scaling** in `CraftWeightResolver` to tame HMFP8 K-cache channel outliers with mathematically invariant dot products.
   - **Power-of-two FP16 range scaling** folded into `RMSNorm.weight` (`eps *= s^2`) + `Linear.weight`/`bias` (`TensorTransform.scale`) to stop FP16 overflow / SEFP8 underflow across deep residual blocks.
   - **AdaLN shift folding & non-rotary K centering** before quantization to remove DC offsets dominating `G32E8` shared exponents.
   - **Export-time safe parameter clamping** (e.g., SnakeBeta `beta_safe` clamped to `[1/65504, 65504]`).
   - Verify `LayerNorm` keeps `force_fp32=True` (default) where variance spans extreme ranges.
4. **Stage 4 — Targeted Weight-Bit Upgrade Before Activation-Bit Upgrade**
   - Use `--quant-groups` to raise only the sensitive weight group (`attention=8`, `ffn=8`, `lmhead=8`) from W4 to W8 while **keeping SEFP8 (`A8`) activations and HMFP8 KV cache**.
   - Check the SSFP8 representative `compile_weights` pitfall ([xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md)): ensure representative samples reflect real weight ranges so the compiler does not pick an out-of-range INT4 compression mode.
5. **Stage 5 — Surgical, Proven-Necessary High-Bit Escalation (Last Resort)**
   - Only when Stages 1–4 fail end-to-end ASIC quality, escalate **only the minimal proven layers/components** (e.g., an output head, final DAC/waveform tail, or one critical `MatMul(..., double_quant=True)`).
   - You must document: (a) the failing end-to-end ASIC metric under `A8`, (b) the binary-search/layer ablation isolating the culprit layer(s), and (c) the measured ASIC latency/memory delta.

## Reference Playbook & Cross-Links

- [Precision Playbook & Proven Remedies](references/precision-playbook.md) — concrete recipes with repository implementations (`qwen3_tts`, `cosyvoice3`, `z_image_turbo`), layer ablation workflow, and approval checklist.
- [xh2-hardware-and-ops](../xh2-hardware-and-ops/SKILL.md) — XH2 `G32E8` / `G32E8S11` formats and `FlashAttention` `p_bits`/`s_bits` contract.
- [exporter-porting-style](../exporter-porting-style/SKILL.md) — R6 fixed default quantization policy.
- [export-debugging](../export-debugging/SKILL.md) — ASIC-first verification workflow.
