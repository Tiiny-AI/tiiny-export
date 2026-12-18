# Fun-ASR-Nano

Run exported Fun-ASR-Nano (`funasr_nano`, `funasr_nano_mlt`) speech recognition packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.funasr_nano.demo --model-dir <package> --audio <sample.wav>
```

Prints the transcript to `stdout` and logs latency / RTF to `stderr`. Use `--language` or `--prompt` to override the transcription instruction.

See `python -m tiiny_example.asr.funasr_nano.demo --help` for all options.
