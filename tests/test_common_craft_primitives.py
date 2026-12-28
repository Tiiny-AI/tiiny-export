"""Unit tests for shared primitives in tiiny_export.exporters.common."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    ceil_multiple,
    dynamic_component_keys,
    has_dynamic_tokens_port,
    inspect_kv_cache_precision,
    load_graph_inputs,
    make_craft_bundle_exporter,
    relpath_or_same,
    required_hmm,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dynamic_port_and_path_helpers(tmp_path: Path) -> None:
    reg = ArtifactRegistry()
    port_file = tmp_path / "c" / "g.ports.json"
    port_file.parent.mkdir(parents=True)
    port_file.write_text(
        json.dumps(
            {
                "graph_inputs": {
                    "active_tokens": {"shape": [1], "dtype": "int32", "packing": None},
                    "key_cache": {"shape": [1, 8, 1024, 128], "dtype": "int8", "packing": {"axis": 3}},
                    "value_cache": {"shape": [1, 8, 1024, 128], "dtype": "int8", "packing": {"axis": 2}},
                }
            }
        ),
        encoding="utf-8",
    )
    hmm_file = tmp_path / "c" / "g.hmm"
    hmm_file.write_text("", encoding="utf-8")
    reg.record_craft_component(
        "comp",
        hmms={512: str(hmm_file)},
        ports={512: str(port_file)},
        assets={},
        index=str(tmp_path / "c" / "w.json"),
        data=str(tmp_path / "c" / "w.bin"),
        request={},
    )
    assert ceil_multiple(513, 512) == 1024
    assert has_dynamic_tokens_port(reg, "comp", 512, tmp_path)
    assert dynamic_component_keys(reg, "comp", tmp_path) == (512,)
    assert "key_cache" in (load_graph_inputs(reg, "comp", 512, tmp_path) or {})
    assert inspect_kv_cache_precision(reg, ("comp",), (512,), tmp_path) == "hmfp8"
    assert relpath_or_same(str(hmm_file), tmp_path) == "c/g.hmm"
    assert required_hmm(reg, "comp", 512, tmp_path) == "c/g.hmm"
    with pytest.raises(RuntimeError):
        required_hmm(reg, "comp", 999, tmp_path)


def test_make_craft_bundle_exporter_delegates(monkeypatch) -> None:
    calls = []

    class _Mod:
        @staticmethod
        def export_craft_bundle(**kwargs):
            calls.append(kwargs)
            return "BUNDLE"

    monkeypatch.setattr("importlib.import_module", lambda name: _Mod)
    fn = make_craft_bundle_exporter("some.module")
    res = fn(model_dir="/m", model_name="n", output_dir="/o", cache_dir="/c", extra=1)
    assert res == "BUNDLE"
    assert calls == [
        {"model_dir": "/m", "model_name": "n", "output_dir": "/o", "cache_dir": "/c", "debug_dir": None, "extra": 1}
    ]


def test_pipeline_graph_entries(tmp_path: Path) -> None:
    from tiiny_export.exporters.common.craft.pipeline import CraftExportPipeline, GraphEntry

    built: list[str] = []

    class _Pipe(CraftExportPipeline):
        def graph_entries(self):
            return (
                GraphEntry("g1", lambda: built.append("g1") or "SPEC1"),
                GraphEntry("g2", lambda: built.append("g2") or "SPEC2"),
            )

    pipe = _Pipe(model_dir=tmp_path, model_name="demo")
    assert pipe.build_graph("g2") == "SPEC2"
    assert built == ["g2"]
    assert pipe.build_graph("missing") is None
    assert pipe.build_graphs() == ["SPEC1", "SPEC2"]
    assert built == ["g2", "g1", "g2"]


def test_safetensors_indexing(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    # The resolver imported below captures the stub types at module scope.
    # Restore its import along with the stubs before real Craft sessions run.
    import tiiny_export.exporters.common.craft as craft

    name = f"{craft.__name__}.weights"
    monkeypatch.setattr(craft, "weights", None, raising=False)
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    for mod_name in (
        "tiiny_craft",
        "tiiny_craft.weights",
        "tiiny_craft.weights.quantization",
        "tiiny_craft.weights.registry",
    ):
        monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    sys.modules["tiiny_craft.weights.quantization"].SEFPQuantizer = object
    sys.modules["tiiny_craft.weights.quantization"].SSFPQuantizer = object
    for sym in ("BindingRegistry", "DerivedConstant", "QuantizationWeight", "SEFPWeight", "Weight"):
        setattr(sys.modules["tiiny_craft.weights.registry"], sym, object)

    from tiiny_export.exporters.common.craft.weights import index_safetensors_dir, index_safetensors_file

    sub = tmp_path / "sub"
    sub.mkdir()
    save_file({"a.weight": torch.zeros(2, 2)}, str(sub / "model.safetensors"))
    assert index_safetensors_dir(tmp_path, "sub", "model.safetensors") == {"a.weight": "sub/model.safetensors"}

    save_file({"b.weight": torch.zeros(2, 2)}, str(tmp_path / "root.safetensors"))
    assert index_safetensors_file(tmp_path, "root.safetensors") == {"b.weight": "root.safetensors"}

    (sub / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x.weight": "part-00001.safetensors"}}), encoding="utf-8"
    )
    assert index_safetensors_dir(tmp_path, "sub", "model.safetensors") == {"x.weight": "sub/part-00001.safetensors"}


def test_graph_rope_and_mask_helpers_present() -> None:
    graph_src = (REPO_ROOT / "tiiny_export" / "exporters" / "common" / "craft" / "graph.py").read_text(encoding="utf-8")
    tree = ast.parse(graph_src)
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"interleaved_to_half_rotate_proj", "interleaved_to_half_rotate_norm"} <= fn_names
    assert "FP16_MASK_FLOOR" in graph_src
