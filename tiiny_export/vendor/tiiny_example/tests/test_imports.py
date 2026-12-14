"""Keep removed compatibility modules out of the package and its callers."""

import ast
import unittest
from importlib.util import resolve_name
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1] / "tiiny_example"
REMOVED = {
    "tiiny_example.common.session",
    "tiiny_example.common.runtime.fixed",
    "tiiny_example.common.vision",
    "tiiny_example.llm.special_tokenizers",
    "tiiny_example.llm.gemma4.image_processor",
    "tiiny_example.llm.qwen3_vl.image_processor",
    "tiiny_example.llm.qwen3_vl.rope",
    "tiiny_example.llm.qwen3_vl.vision_inputs",
    "tiiny_example.ocr.minicpmv4_5.session",
}


class ImportTests(unittest.TestCase):
    def test_no_compatibility_modules(self):
        for name in REMOVED:
            path = PACKAGE.parent.joinpath(*name.split("."))
            self.assertFalse(path.with_suffix(".py").exists() or path.is_dir(), name)

    def test_no_legacy_imports(self):
        for path in PACKAGE.rglob("*.py"):
            package = ".".join(path.parent.relative_to(PACKAGE.parent).parts)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = resolve_name("." * node.level + (node.module or ""), package)
                    names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    if any(name == old or name.startswith(old + ".") for old in REMOVED):
                        self.fail(f"{path}:{node.lineno} imports {name}")
