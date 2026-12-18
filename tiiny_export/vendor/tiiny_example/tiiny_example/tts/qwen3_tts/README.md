# Qwen3-TTS

Run exported Qwen3-TTS (`qwen3_tts_0.6b_custom_voice`, `qwen3_tts_1.7b_custom_voice`, `qwen3_tts_1.7b_voice_design`, `qwen3_tts_0.6b_base`, `qwen3_tts_1.7b_base`) packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.qwen3_tts.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." --output output/qwen3_tts.wav
```

Saves the synthesized 24 kHz WAV file to `--output` and logs timing statistics to `stderr`. Use `--voice` on CustomVoice exports, `--instruct` on VoiceDesign/1.7B exports, and `--ref-audio <ref.wav>` on Base voice-cloning exports.

See `python -m tiiny_example.tts.qwen3_tts.demo --help` for all options.

## Extra Dependencies

Base voice-cloning packages (`*_base` with `--ref-audio`) require `onnxruntime` for the speaker embedding extractor:

```bash
uv pip install onnxruntime
```
