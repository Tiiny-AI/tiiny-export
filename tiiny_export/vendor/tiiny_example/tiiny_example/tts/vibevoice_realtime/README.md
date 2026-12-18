# VibeVoice Realtime 0.5B

Run exported VibeVoice-Realtime (`vibevoice_realtime_0.5b`) streaming text-to-speech packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.vibevoice_realtime.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." \
    --output output/vibevoice_realtime.wav
```

Saves the synthesized 24 kHz WAV file to `--output` and logs timing statistics to `stderr`. Use `--voice <name>` to select one of the exported `voices/*.safetensors` speaker prompts.

See `python -m tiiny_example.tts.vibevoice_realtime.demo --help` for all options.
