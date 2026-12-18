# OmniVoice

Run exported OmniVoice (`omnivoice`) text-to-speech packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.omnivoice.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." --output output/omnivoice.wav
```

Saves the synthesized 24 kHz WAV file to `--output` and logs timing statistics to `stderr`. Pass `--ref-audio <ref.wav>` and `--ref-text "..."` for zero-shot voice cloning.

See `python -m tiiny_example.tts.omnivoice.demo --help` for all options.

## Extra Dependencies

Voice cloning (`--ref-audio`) runs the exported CPU ONNX reference audio encoder:

```bash
uv pip install onnxruntime
```
