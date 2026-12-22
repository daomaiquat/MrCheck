"""Dataset compatibility views preserve bytes and reject local divergence."""

import pytest

from scripts.prepare_workspace import copy_verified


def test_copy_keeps_exact_bytes_and_is_idempotent(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_bytes(' {"text":"Tiếng Việt"}\r\n'.encode("utf-8"))
    target = tmp_path / "view/data.jsonl"
    assert copy_verified(source, target)
    assert target.read_bytes() == source.read_bytes()
    assert not copy_verified(source, target)


def test_copy_refuses_to_overwrite_local_data(tmp_path):
    source, target = tmp_path / "source", tmp_path / "local"
    source.write_bytes(b"tracked")
    target.write_bytes(b"local changes")
    with pytest.raises(ValueError, match="differs"):
        copy_verified(source, target)
    assert target.read_bytes() == b"local changes"
