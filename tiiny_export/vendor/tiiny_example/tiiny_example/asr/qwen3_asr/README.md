# Qwen3-ASR

Run exported Qwen3-ASR and Qwen3-ForcedAligner (`qwen3_asr_0.6b`, `qwen3_asr_1.7b`, `qwen3_forcedaligner_0.6b`) packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.qwen3_asr.demo --model-dir <package> --audio <sample.wav>
```

Prints the transcribed text (or aligned token timestamps for ForcedAligner packages) to `stdout` and logs latency / RTF to `stderr`.

See `python -m tiiny_example.asr.qwen3_asr.demo --help` for all options.
