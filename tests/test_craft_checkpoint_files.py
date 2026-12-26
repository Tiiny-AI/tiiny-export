from __future__ import annotations

from pathlib import Path

import pytest

from tiiny_export.exporters.common.craft.build import _checkpoint_files


@pytest.mark.parametrize("name", ["model.safetensors", "model.pt", "audiovae.pth", "parakeet.nemo", "sub/flow.bin"])
def test_replaced_weights_change_the_request(tmp_path: Path, name: str) -> None:
    weights = tmp_path / name
    weights.parent.mkdir(exist_ok=True)
    weights.write_bytes(b"old")
    before = _checkpoint_files(tmp_path)
    weights.write_bytes(b"retrained")
    assert name in before
    assert _checkpoint_files(tmp_path) != before


def test_single_archive_and_unrelated_files(tmp_path: Path) -> None:
    archive = tmp_path / "parakeet.nemo"
    archive.write_bytes(b"x")
    (tmp_path / "README.md").write_text("x")
    assert list(_checkpoint_files(archive)) == ["parakeet.nemo"]
    assert list(_checkpoint_files(tmp_path)) == ["parakeet.nemo"]
