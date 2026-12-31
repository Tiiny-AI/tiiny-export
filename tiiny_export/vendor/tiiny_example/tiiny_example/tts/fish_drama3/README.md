# Fish Audio Drama 3 on XH2

[Install TiinyExample](../../../README.md#install) and point `MODEL` to your exported Drama 3 package.

```bash
MODEL=/path/to/drama-3
python -m tiiny_example.tts.fish_drama3.demo --model-dir "$MODEL" \
  --text "Welcome to the show." --output output/demo.wav
```

Use either `--text` or `--text-file`. The demo splits long text automatically and saves a 44.1 kHz mono WAV.

## Clone a voice

Pair each recording with its exact transcript. Use a UTF-8 file for long passages.

```bash
python -m tiiny_example.tts.fish_drama3.demo --model-dir "$MODEL" \
  --ref-audio voice.wav --ref-text "The train leaves at noon." \
  --text-file input.txt --output output/story.wav
```

## Generate dialogue

Use the same speaker IDs in the transcripts and dialogue. IDs range from 0 to 15 and default to 0.

```bash
python -m tiiny_example.tts.fish_drama3.demo --model-dir "$MODEL" \
  --ref-audio a.wav --ref-text '<|speaker:0|> I packed the bags.' \
  --ref-audio b.wav --ref-text '<|speaker:1|> I bought the tickets.' \
  --text '<|speaker:0|> Ready to go? <|speaker:1|> Almost!' \
  --output output/dialogue.wav
```

## Options

- `--output-dir DIR` saves NumPy codes. Add `--output FILE.wav` to save both formats.
- `--prompt-tokens FILE.npy` accepts integer reference codes shaped `[10, frames]`. Pair it with `--ref-text`.
- `--single-chunk` disables text splitting. `--merge-codes` joins generated codes before audio decoding.
- `--seed` defaults to 42. `--max-tokens` defaults to 1,024 audio frames per chunk.
- `--reference-sampling` enables an alternative sampler with or without reference audio.
  Choose `--reference-sampling-fallback argmax` (default) or `ras` for repeated tokens.

Run `python -m tiiny_example.tts.fish_drama3.demo --help` for all options.
