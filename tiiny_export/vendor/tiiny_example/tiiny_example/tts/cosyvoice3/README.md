# CosyVoice3 RL

Run exported Fun-CosyVoice3 (`cosyvoice3_0.5b_rl`) zero-shot voice-cloning packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.cosyvoice3.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." \
    --ref-audio <ref.wav> --ref-text "Reference prompt transcript." \
    --output output/cosyvoice3.wav
```

Saves the synthesized 24 kHz WAV file to `--output` and logs timing statistics to `stderr`.

See `python -m tiiny_example.tts.cosyvoice3.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install onnxruntime
```
