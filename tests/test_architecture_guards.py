"""Static architecture and style guards enforcing R1-R6 across all exporters."""

from __future__ import annotations

import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORTERS_ROOT = REPO_ROOT / "tiiny_export" / "exporters"
FAMILIES = ("llm", "ocr", "embedding", "image_gen", "tts", "asr")
SDK_FREE_FILES = ("specs.py", "craft/specs.py", "config_builder.py", "exporter.py")
FORBIDDEN_SDK_IMPORTS = {"tiiny_ir", "tiiny_craft", "mlir_hmcc", "torch"}
FORBIDDEN_LEGACY_IMPORTS = {"xhquant", "xhquanttool", "BaseModelExporter", "BaseSimpleExporter", "DynamicModule"}

# Allowlists that shrink to empty sets as Phase 3 / Phase 4 complete.
KNOWN_MISSING_MAIN_GUARD: set[str] = set()
KNOWN_CONFIG_BUILDER_CRAFT_IMPORTS: set[str] = set()
KNOWN_PREEXISTING_R1_IMPORTS = {
    "ocr/firered_ocr/craft/export.py -> tiiny_export.exporters.llm.qwen3_vl.craft.graph",
    "ocr/firered_ocr/craft/export.py -> tiiny_export.exporters.llm.qwen3_vl.craft.model",
    "ocr/minicpm_ocr/craft/export.py -> tiiny_export.exporters.llm.minicpmv4_6.craft.graph",
    "ocr/minicpm_ocr/craft/export.py -> tiiny_export.exporters.llm.minicpmv4_6.craft.model",
    "ocr/unlimited_ocr/craft/export.py -> tiiny_export.exporters.ocr.unlimited_svg.craft.export",
}
KNOWN_TORCH_IN_CONFIG_BUILDER = {
    "embedding/qwen3_vl_embedding/config_builder.py",
    "embedding/qwen3_vl_reranker/config_builder.py",
    "llm/minicpmv4_5/config_builder.py",
    "llm/minicpmv4_6/config_builder.py",
    "llm/qwen3_5/config_builder.py",
    "llm/qwen3_5_moe/config_builder.py",
    "llm/qwen3_moe_vl/config_builder.py",
    "llm/qwen3_vl/config_builder.py",
    "ocr/firered_ocr/config_builder.py",
}


def _iter_model_dirs() -> list[tuple[str, Path]]:
    dirs: list[tuple[str, Path]] = []
    for fam in FAMILIES:
        for path in sorted((EXPORTERS_ROOT / fam).iterdir()):
            if path.is_dir() and not path.name.startswith("__") and path.name != "licenses":
                dirs.append((fam, path))
    return dirs


def _top_level_imports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _all_imported_modules(tree: ast.AST) -> list[tuple[str | None, int, list[str]]]:
    items: list[tuple[str | None, int, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                items.append((alias.name, 0, [alias.name]))
        elif isinstance(node, ast.ImportFrom):
            items.append((node.module, node.level, [alias.name for alias in node.names]))
    return items


def test_r1_no_cross_model_sibling_imports() -> None:
    violations: list[str] = []
    for fam, model_dir in _iter_model_dirs():
        model_name = model_dir.name
        for py_file in sorted(model_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel_parts = py_file.relative_to(model_dir).parts
            depth_inside_model = len(rel_parts)  # 1 for top-level file, 2 for craft/file.py
            for module, level, _names in _all_imported_modules(tree):
                if level > 0:
                    if level > depth_inside_model:
                        violations.append(
                            f"{py_file.relative_to(EXPORTERS_ROOT)}: relative level={level} escapes model dir"
                        )
                    continue
                if module and module.startswith("tiiny_export.exporters."):
                    parts = module.split(".")
                    if len(parts) >= 4 and parts[2] in FAMILIES:
                        target_fam, target_model = parts[2], parts[3]
                        if (target_fam, target_model) != (fam, model_name):
                            entry = f"{py_file.relative_to(EXPORTERS_ROOT)} -> {module}"
                            if entry not in KNOWN_PREEXISTING_R1_IMPORTS:
                                violations.append(entry)
    assert not violations, "R1 cross-model imports found:\n" + "\n".join(violations)


def test_r3_no_legacy_xhquant_or_hmonnx_imports() -> None:
    violations: list[str] = []
    for py_file in sorted((REPO_ROOT / "tiiny_export").rglob("*.py")):
        if "vendor" in py_file.parts or "__pycache__" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for module, _level, names in _all_imported_modules(tree):
            if module and module.split(".")[0] in FORBIDDEN_LEGACY_IMPORTS:
                violations.append(f"{py_file.relative_to(REPO_ROOT)} imports {module}")
            for name in names:
                if name in FORBIDDEN_LEGACY_IMPORTS:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} imports symbol {name}")
    assert not violations, "R3 legacy imports found:\n" + "\n".join(violations)


def test_sdk_free_boundaries() -> None:
    violations: list[str] = []
    for fam, model_dir in _iter_model_dirs():
        for rel in SDK_FREE_FILES:
            target = model_dir / rel
            if not target.is_file():
                continue
            rel_str = target.relative_to(EXPORTERS_ROOT).as_posix()
            tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
            top = _top_level_imports(tree)
            bad = top & FORBIDDEN_SDK_IMPORTS
            if rel == "config_builder.py" and rel_str in KNOWN_TORCH_IN_CONFIG_BUILDER:
                # safetensors.torch is used in some existing LLM config builders; disallow tiiny_ir/tiiny_craft/torch
                bad = bad - {"safetensors"}
                # Note: those import safetensors.torch, not top-level torch
            if bad:
                violations.append(f"{rel_str}: top-level SDK/torch imports {sorted(bad)}")

    for rel in ("common/craft/build.py", "common/craft/dynamic.py", "common/craft/windowing.py"):
        target = EXPORTERS_ROOT / rel
        tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
        bad = _top_level_imports(tree) & FORBIDDEN_SDK_IMPORTS
        if bad:
            violations.append(f"{rel}: top-level SDK/torch imports {sorted(bad)}")
    assert not violations, "SDK-free boundary violations:\n" + "\n".join(violations)


def test_craft_export_main_guards() -> None:
    missing: set[str] = set()
    for py_file in sorted(EXPORTERS_ROOT.rglob("craft/export.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        has_main_fn = any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
        has_guard = '__name__ == "__main__"' in src or "__name__ == '__main__'" in src
        if has_main_fn and not has_guard:
            missing.add(py_file.relative_to(EXPORTERS_ROOT).as_posix())
    unexpected = missing - KNOWN_MISSING_MAIN_GUARD
    assert not unexpected, f"Unexpected craft/export.py missing __main__ guard: {sorted(unexpected)}"


def test_no_config_builder_reverse_craft_imports() -> None:
    found: set[str] = set()
    for py_file in sorted(EXPORTERS_ROOT.rglob("config_builder.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for module, level, _names in _all_imported_modules(tree):
            if not module:
                continue
            if level > 0 and (module == "craft" or module.startswith("craft.")):
                found.add(py_file.relative_to(EXPORTERS_ROOT).as_posix())
            elif ".craft." in module or module.endswith(".craft"):
                if not module.startswith("tiiny_export.exporters.common.craft"):
                    found.add(py_file.relative_to(EXPORTERS_ROOT).as_posix())
    unexpected = found - KNOWN_CONFIG_BUILDER_CRAFT_IMPORTS
    assert not unexpected, f"Unexpected config_builder -> craft imports: {sorted(unexpected)}"
