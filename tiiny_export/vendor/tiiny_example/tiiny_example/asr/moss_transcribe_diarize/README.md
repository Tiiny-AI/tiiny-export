# MOSS-Transcribe-Diarize

Run exported MOSS-Transcribe-Diarize (`moss_transcribe_diarize`) speaker-diarized transcription packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.moss_transcribe_diarize.demo --model-dir <package> --audio <sample.wav>
```

Prints the speaker-labeled, timestamped transcript to `stdout` and logs latency / RTF to `stderr`.

See `python -m tiiny_example.asr.moss_transcribe_diarize.demo --help` for all options.
