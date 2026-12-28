import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from scripts.qwen4_decode.layouts import link_variants
from tiiny_export.exporters.common.craft import CraftGraphSpec
from tiiny_export.exporters.llm.qwen4_moe.craft.export import BLOCK_NAMES, Qwen4MoeCraftPipeline
from tiiny_export.exporters.llm.qwen4_moe.craft.graph import Qwen4MoeGraph


ORIGIN_SHA256 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
INDEX_SHA256 = "44179f3e0dfd049129f0d21546329bb71bb695b805fa3dc5e9221edeae92e033"


class Shortlist(Qwen4MoeCraftPipeline):
    def build_graph_for_length(self, sequence_length):
        built = Qwen4MoeGraph(self.config, sequence_length, self.context_length, self.precision, shortlist=True).build()
        return CraftGraphSpec(
            component=self.component_name,
            bucket=sequence_length,
            name="fable_short_o3",
            weight_group=self.component_name,
            program=built.program,
            registry=built.registry,
            compile_options=replace(self.compile_options(), opt_level=3),
            block_names={**BLOCK_NAMES, "Qwen4MoeShortlistHead": "head"},
        )


def build(root, work, output):
    model = root / "current/model"
    raw = (model / "llm/weights.bin.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError("Expected the pinned Fable5 256K model")
    if hashlib.sha256((root / "origin/config.json").read_bytes()).hexdigest() != ORIGIN_SHA256:
        raise ValueError("Expected the pinned Qwen4 configuration")
    pipeline = Shortlist(
        model_dir=root / "origin",
        model_name="qwen4_35b_a3b",
        context_length=262144,
        input_sequence_lengths=(1,),
        int8=False,
        quant_groups=None,
        cache_hmfp=True,
        expected_num_layers=40,
    )
    specs, (graph,), _ = pipeline.compile(cache_dir=work / "cache", debug_dir=work / "ir", max_concurrent=1)
    resolver = pipeline.create_resolver("llm", specs[0].registry, work / "cache/params")

    def reject(key):
        raise ValueError(f"Unexpected weight conversion for {key}")

    link_variants(graph, graph, [graph], json.loads(raw), reject, output, resolver)
    config = json.loads((model / "config.json").read_text())
    base = json.loads((model / config["decode_ports_path"]).read_text())
    ports = json.loads((output / "ports" / f"{graph.name}.json").read_text())
    for field in ("graph_inputs", "layer_ports", "shared_ports", "cache_layouts", "stages", "capacity", "steps"):
        if ports[field] != base[field]:
            raise ValueError(f"Incompatible decoder field {field}")
    if ports["graph_results"] != [*base["graph_results"], "short_scores", "short_ids"]:
        raise ValueError("Unexpected changes to decoder outputs")
    metadata = {
        "base_index_sha256": INDEX_SHA256,
        "decode_path": config["decode_path"],
        "prefill_path": config["prefill_path"],
        "alternatives": {"logits": f"{graph.name}_graph.strip.hmm"},
        "weight_manifests": {"single": "weights.bin.json"},
        "shortlist": True,
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "work", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.work.resolve(), args.output.resolve())
