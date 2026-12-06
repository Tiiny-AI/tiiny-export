## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issue

<!-- Link any related issue, e.g. Fixes #123 -->

## Type of Change

- [ ] Bug fix
- [ ] New model exporter
- [ ] Refactor / infrastructure improvement
- [ ] Documentation update
- [ ] CI / build / packaging

## Validation

<!-- List the commands run, affected model types / stages / buckets tested, and verification results. -->

```bash
# Example:
# ruff check tiiny_export
# tiiny-export --model-type <type> list-stages
```

## General Checklist

- [ ] `ruff check tiiny_export` passes with no new warnings or errors
- [ ] No hardcoded internal paths (`/data/`, `/home/`, `/Users/`), credentials, or proprietary binaries introduced
- [ ] Model/tensor loading uses safe defaults (`trust_remote_code=False`, `safetensors` or `torch.load(..., weights_only=True)`)
- [ ] Documentation updated if CLI flags, stage names, buckets, or `config.json` fields changed

## New / Modified Model Exporter Checklist

<!-- Complete this section when adding or modifying an exporter under `tiiny_export/exporters/`. -->

- [ ] Model type registered in `tiiny_export/exporters/registry.py` with explicit `transformers` version bounds
- [ ] Follows the Craft-only NPU pipeline (`craft/`) with explicit `ComponentSpec` declarations (`craft`, `cpu_onnx`, `runtime`) and thin `exporter.py` orchestration (see `AGENTS.md` and `docs/contributing.md`)
- [ ] **Third-party & License Compliance**:
  - [ ] No unnecessary vendored third-party modeling files (prefer loading from installed `transformers` / `diffusers` or pure Craft declarations)
  - [ ] Any bundled third-party code retains file-level Copyright/License headers and is recorded in the family's `THIRD_PARTY_NOTICES.txt`
  - [ ] Upstream source license is compatible with this repository's Apache-2.0 license, and checkpoint terms are documented separately
- [ ] **Model Documentation**:
  - [ ] Added or updated `docs/models/<family>/<model>.md` following the 4-section template in `docs/contributing.md`
  - [ ] Linked from `docs/models/README.md` (and the family `README.md`)
  - [ ] Verified all documented CLI commands and relative links
