# Nemotron 3.5 Transcribe 30B-A4B

Run exported NVIDIA Nemotron-3.5-Transcribe (`nemotron3_5_transcribe_30b_a4b`) hybrid Mamba-2 / Sparse-MoE / MTP packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.nemotron3_5_transcribe.demo --model-dir <package> --audio <sample.wav>
```

Prints the transcript to `stdout` and logs latency / RTF to `stderr`. Use `--prompt` to override the default transcription instruction from `processor_config.json`.

See `python -m tiiny_example.asr.nemotron3_5_transcribe.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install onnxruntime
```
