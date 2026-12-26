"""Parakeet caches must never hand one checkpoint's data to another."""

from __future__ import annotations

import importlib
import io
import os
import sys
import tarfile
import tempfile
import types

import pytest
import torch
from safetensors.torch import load_file

from tiiny_export.exporters.asr.parakeet_tdt import assets


EMBED = "decoder.prediction.embed.weight"


def _checkpoint(directory, value, mtime=None):
    directory.mkdir(exist_ok=True)
    payload = io.BytesIO()
    torch.save({EMBED: torch.full((2, 2), value)}, payload)
    archive = directory / "model.nemo"
    with tarfile.open(archive, "w") as tar:
        for name, data in (
            ("model_weights.ckpt", payload.getvalue()),
            ("x_tokenizer.model", f"spm{value}".encode()),
            ("x_vocab.txt", b"vocab"),
            ("x_tokenizer.vocab", b"spe"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    if mtime is not None:
        os.utime(archive, (mtime, mtime))
    return directory


@pytest.fixture
def private_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_each_checkpoint_gets_its_own_extraction(private_tmp):
    first = _checkpoint(private_tmp / "a", 1.0)
    second = _checkpoint(private_tmp / "b", 2.0, mtime=1_000_000)

    for directory, value in ((first, 1.0), (second, 2.0)):
        assert assets.extract_embedding(str(directory))[0, 0].item() == value
        vocab = assets.extract_vocab_assets(str(directory), str(private_tmp / "out"))
        with open(vocab["spm"]) as stream:
            assert stream.read() == f"spm{value}"

    # Replacing the archive in place invalidates the entry too.
    _checkpoint(first, 3.0, mtime=2_000_000)
    assert assets.extract_embedding(str(first))[0, 0].item() == 3.0


def test_craft_conversion_is_not_shared_between_checkpoints(private_tmp, monkeypatch):
    # The resolver base class needs the compiler SDK; the converter under test does not.
    base = types.ModuleType("tiiny_export.exporters.common.craft.weights")
    base.CraftWeightResolver = object
    monkeypatch.setitem(sys.modules, base.__name__, base)
    name = "tiiny_export.exporters.asr.parakeet_tdt.craft.weights"
    monkeypatch.delitem(sys.modules, name, raising=False)
    convert = importlib.import_module(name).ensure_safetensors_from_nemo
    monkeypatch.delitem(sys.modules, name)

    first = _checkpoint(private_tmp / "a", 1.0)
    second = _checkpoint(private_tmp / "b", 2.0, mtime=1_000_000)
    target = private_tmp / "cache" / "model.safetensors"
    results = [convert(d / "model.nemo", target) for d in (first, second)]

    assert [load_file(path)[EMBED][0, 0].item() for path in results] == [1.0, 2.0]
