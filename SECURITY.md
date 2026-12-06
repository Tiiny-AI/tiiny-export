# Security Policy

## Supported Versions

Security fixes are applied to the active Craft release branch (`main`):

| Version / Branch | Supported |
| --- | --- |
| `main` (`0.1.x`) | Yes |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

Instead, report vulnerabilities privately through GitHub Private Vulnerability Reporting:

- https://github.com/Tiiny-AI/tiiny-export/security/advisories/new

Please include as much of the following information as possible to help us reproduce and triage the issue quickly:

- Description of the vulnerability and potential impact
- Affected component, file path, or CLI command (`--model-type`, stage, or packaging step)
- Minimal reproduction steps or proof-of-concept
- Environment details (`tiiny-export` commit/version, OS/architecture, Python, `torch`, and `transformers` versions)

## Response Timeline

- **Acknowledgment**: within 3 business days
- **Initial triage and severity assessment**: within 7 business days
- **Fix and coordinated disclosure**: we will work with the reporter on remediation and disclosure timing once confirmed

## Scope and Safe Usage Notes

- **In scope**: `tiiny_export` source code, CLI argument handling, checkpoint/asset loading, deserialization, and packaging logic in this repository.
- **Untrusted checkpoints**: Always verify the provenance of model checkpoints before exporting. `tiiny-export` prefers `safetensors`, `trust_remote_code=False`, and `weights_only=True` when loading weights; avoid exporting untrusted pickle-based checkpoints.
- **Companion toolchain and third-party models**: If an issue originates in the companion compiler environment (`tiiny-export-env` / Docker images) or an upstream Hugging Face model/library, please note the exact package and version in your private report so we can route or coordinate with upstream maintainers.
