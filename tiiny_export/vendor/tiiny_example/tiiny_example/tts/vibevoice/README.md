# VibeVoice 1.5B

Run exported VibeVoice (`vibevoice_1.5b`) text-to-speech packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.vibevoice.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." \
    --ref-audio <ref.wav> --output output/vibevoice.wav
```

Saves the synthesized 24 kHz WAV file to `--output` and logs timing statistics to `stderr`.

See `python -m tiiny_example.tts.vibevoice.demo --help` for all options.
