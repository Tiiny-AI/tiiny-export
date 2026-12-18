# Whisper Large-v3-Turbo

Run exported Whisper (`whisper_large_v3_turbo`) speech recognition and translation packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.whisper.demo --model-dir <package> --audio <sample.wav>
```

Prints the transcript to `stdout` and logs latency / RTF to `stderr`. Use `--language` to pin the spoken language, `--task translate` for English translation, and `--timestamps` to keep timestamp tokens.

See `python -m tiiny_example.asr.whisper.demo --help` for all options.
