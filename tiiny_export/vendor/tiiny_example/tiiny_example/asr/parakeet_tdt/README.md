# Parakeet-TDT 0.6B v3

Run exported Parakeet-TDT (`parakeet_tdt_0.6b_v3`) FastConformer Token-and-Duration Transducer packages. Complete the [installation](../../../README.md#install) first,
then run from the `tiiny_example` directory with an exported runtime package.

```bash
python -m tiiny_example.asr.parakeet_tdt.demo --model-dir <package> --audio <sample.wav>
```

Prints the greedy TDT transcript to `stdout` and logs latency / RTF to `stderr`.

See `python -m tiiny_example.asr.parakeet_tdt.demo --help` for all options.

## Extra Dependencies

```bash
uv pip install onnxruntime
```
