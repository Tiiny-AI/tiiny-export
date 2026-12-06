# Getting Started

Use Python 3.12–3.14 and install the environment with `uv sync` as described in the root [README](../README.md). A model directory needs weights, configuration, and tokenizer/processor files; model-specific assets and checkpoint preparation steps are documented on its model page.

Activate the environment before exporting, and resync after updating an existing editable checkout to register new commands.

```bash
tiiny-export --model-type qwen3_0.6b --model-dir /models/Qwen3-0.6B \
  --work-dir work_dirs --output-dir output --output-name qwen3-runtime
```

Native Craft builds compile SDK bundles and emit unified `<component>/{weights.bin,weights.bin.json,<stem>.hmm}` layouts recorded under `weight_manifests` in `config.json`.

Omitting a subcommand runs a full `export`. Shared options must come before a subcommand. Inspect `output/qwen3-runtime/` for `config.json`, `artifacts.json`, and `logs/`.

| Goal | Command | Result |
|---|---|---|
| Inspect stages | `list-stages` | no artifacts |
| Run one component | `stage <name>` | partial manifest |
| Package existing artifacts | `package` | requires a complete manifest |

Use manifest-based `package` for existing compiled artifacts, `--skip-postprocess` to skip final packaging, and `--reuse-artifacts` to load an existing manifest.
