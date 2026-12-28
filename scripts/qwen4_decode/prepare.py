import argparse
import hashlib
import json
import shutil
from pathlib import Path


SERVER_SHA256 = "c3885694c54c90c174e8571dadc984659db852fdbd9dd9d3482e9f770d391336"


def adapt(source):
    if hashlib.sha256(source.encode()).hexdigest() != SERVER_SHA256:
        raise ValueError("Use the original Fable5 server from tiiny-craft-runtime:v6")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Expected one occurrence of {old!r}")
        source = source.replace(old, new)

    replace("import asyncio", "import asyncio\nfrom decode import Decode, load_candidates")
    replace(
        "                model = Qwen4MoeModel(model_dir)\n"
        "            else:\n                model = Qwen3_5Model(model_dir)",
        """                model = Qwen4MoeModel(model_dir)
                try:
                    load_candidates(model, Path(__file__).resolve().parent / "graphs")
                except BaseException:
                    model.close()
                    raise
            else:
                raise ValueError("This benchmark requires Qwen4 Fable5")""",
    )
    replace("    model.reset_state()", "    trial = Decode(model, gen_cfg, thinking_budget)\n    model.reset_state()")
    replace(
        'model.prefill.run_named(inputs, outputs=("logits", "ple_conv_out"))\n            logits = out["logits"]',
        'trial.prefill(inputs, past_length + current_length == input_length)\n            logits = out.get("logits")',
    )
    replace("    generated: list[int] = []", "    trial.begin()\n    generated: list[int] = []")
    replace("scores = logits.reshape(", "scores = None if isinstance(logits, int) else logits.reshape(")
    replace("token = int((scores.argmax()", "token = logits if scores is None else int((scores.argmax()")
    start = source.index("        token_embeddings = F.embedding", source.index("def _generate_stream("))
    end = source.index("    if generated:", start)
    source = (
        source[:start]
        + "        logits = trial.step(token, input_length + step, next_position + step)\n\n"
        + source[end:]
    )
    replace(
        '        "completion_tokens": len(generated),',
        '        "completion_tokens": len(generated),\n        "metrics": trial.finish(generated),',
    )
    compile(source, "server.py", "exec")
    return source


def prepare(server, graphs, output):
    if not (graphs / "config.json").is_file():
        raise ValueError("Missing graph manifest")
    text = server.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != "bf82477d9e615e4c0c7e045f12f78ee1affd5347b6113221646bd27f4820356e":
        text = adapt(text)
    accelerated = json.loads((graphs / "config.json").read_text()).get("shortlist", False)
    if accelerated:
        text = text.replace(
            "from decode import Decode, load_candidates",
            "from fast_decode import FastDecode as Decode, load_fast as load_candidates",
        ).replace(
            "trial = Decode(model, gen_cfg, thinking_budget)",
            "trial = Decode(model, gen_cfg, thinking_budget)\n    trial.trial_sampler = sampler",
        )
        if text.count("trial.trial_sampler = sampler") != 1 or "from fast_decode" not in text:
            raise ValueError("Could not install the one-token fast path")
        compile(text, "server.py", "exec")
    output.mkdir(parents=True)
    if accelerated:
        shutil.copyfile(Path(__file__).with_name("fast_decode.py"), output / "fast_decode.py")
        shutil.copyfile(Path(__file__).with_name("check_shortlist.py"), output / "time_model.py")
    (output / "server.py").write_text(text)
    for name in ("benchmark.py", "decode.py"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    shutil.copytree(graphs, output / "graphs")
    lines = []
    for path in sorted(output.rglob("*")):
        if path.is_file():
            with path.open("rb") as f:
                lines.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {path.relative_to(output)}")
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("server", "graphs", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.server, args.graphs, args.output)
