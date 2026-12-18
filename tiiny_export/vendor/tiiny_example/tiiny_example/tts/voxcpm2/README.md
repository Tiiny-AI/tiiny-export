# VoxCPM2

Run exported VoxCPM2 (`voxcpm2`) text-to-speech packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.tts.voxcpm2.demo --model-dir <package> \
    --text "Hello, welcome to Tiiny Pocket text to speech." \
    --output output/voxcpm2.wav
```

Saves the synthesized 44.1 kHz WAV file to `--output` and logs timing statistics to `stderr`.

See `python -m tiiny_example.tts.voxcpm2.demo --help` for all options.
