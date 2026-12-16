# Exporter Porting Style: Pre-Check & Post-Check Gate

Execute both checks on every task touching `tiiny_export/exporters/<family>/<model>/`.

## 1. Pre-Check (Before Editing)

1. Inspect the model directory's existing `specs.py`, `exporter.py`, `config_builder.py`, and `craft/{specs,export,weights,graph,model}.py`.
2. Identify the downstream runtime consumer in `tiiny_export/vendor/tiiny_example/` (or external runtime) and verify which `config.json` keys and `ports.json` contracts it reads.
3. Confirm which graph style (`@program`/`@component` vs explicit `tir.GraphBuilder`) the model already uses (R7).
4. Record the model's existing default quantization (`W4`/`W8`, `--quant-groups`, KV cache precision) so it is never altered silently (R6).

## 2. Post-Check (Before Reporting Done)

Check every item on all touched files:

- **R1 (Isolation)**: Zero imports from sibling model directories (`from ..other_model` or `tiiny_export.exporters.<fam>.<other>`).
- **R2 (Layout & Import Boundaries)**:
  - `specs.py`, `craft/specs.py`, `config_builder.py`, and `exporter.py` have **zero** top-level imports of `tiiny_ir`, `tiiny_craft`, `mlir_hmcc`, or `torch`.
  - `config_builder.py` has **zero** imports from `.craft.*` (only `common.craft.dynamic` is allowed).
  - `craft/export.py` guards `main()` with `if __name__ == "__main__":`.
  - No `/data/model/...` internal defaults and no empty placeholder directories.
- **R3 (Craft-Only)**: Zero `xhquant`, `xhquanttool`, `BaseModelExporter`, `BaseSimpleExporter`, `DynamicModule`, or fabricated ONNX paths.
- **R4 (Assets & Checkpoints)**: Compute stays in Craft graphs; runtime tables use `.safetensors`; checkpoint files on disk are untouched.
- **R5 (`config.json`)**: Only runtime-consumed keys; no raw HF config dumps, graph I/O shape/dtype copies, prose notes, or naming templates; any ABI change matches runtime.
- **R6 (Precision)**: Default W4/W8 and `--quant-groups` preserved; no unverified blanket `A16` / `HMFP(16, 16)` / FP16-KV fallback.
- **R7 (Graph Style & Cache Hygiene)**:
  - Single graph style across the model directory; explicit I/O dict literals in `craft/graph.py`; tower modules import `common.craft.graph.GraphBuilder` acyclically.
  - Ops and submodules constructed in `__init__` (RAII); no bare `nn.Module()` attribute mutation.
  - `CraftBuildGroup.params`, `checkpoint_configs`, and resolver dirs scoped strictly per group; static topology single-sourced in `specs.py`.
- **R8 (Validation & Docs)**:
  - Run `ruff check tiiny_export`.
  - Run `pytest tests/test_architecture_guards.py` (plus `test_specs_and_groups.py` / `test_config_builders_golden.py` when specs or configs changed).
  - Verify compiled output against HF reference on **XH2 ASIC** (not routine ISIM).
  - Update `registry.py` and `docs/models/<family>/<model>.md` if public specs/stages/buckets/options changed.

## 3. Repository Static Guard Mapping

| Guard Test (`tests/`) | Enforces |
|---|---|
| `test_architecture_guards.py::test_r1_no_cross_model_sibling_imports` | R1 cross-model isolation |
| `test_architecture_guards.py::test_r3_no_legacy_xhquant_or_hmonnx_imports` | R3 zero legacy quantizer imports |
| `test_architecture_guards.py::test_sdk_free_boundaries` | R2 SDK-free & torch-free top-level files |
| `test_architecture_guards.py::test_craft_export_main_guards` | R2 `__main__` guard on `craft/export.py` |
| `test_architecture_guards.py::test_no_config_builder_reverse_craft_imports` | R2 unidirectional `config_builder.py` |
| `test_specs_and_groups.py` | R2/R3/R6 spec, build-group, and default W4/W8 options |
| `test_config_builders_golden.py` | R5 golden `config.json` snapshots |
