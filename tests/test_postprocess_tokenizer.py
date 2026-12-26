"""Tokenizer assets must be found whatever characters the model directory contains."""

from __future__ import annotations

import pytest

from tiiny_export.core.postprocess import copy_tokenizer_files


@pytest.mark.parametrize("name", ["Qwen3 [bf16]", "model[1]", "what?", "a*b"])
def test_copy_tokenizer_files_treats_model_dir_literally(tmp_path, name):
    source = tmp_path / name
    source.mkdir()
    (source / "tokenizer.json").write_text("{}")
    target = tmp_path / "out"

    copy_tokenizer_files(str(source), str(target))

    assert [path.name for path in target.iterdir()] == ["tokenizer.json"]
