"""Generic helpers: chunked ranges, JSON files, file checks."""

import json
from pathlib import Path

import pytest

from seisnn.io.jsonio import read_json, write_json_atomic
from seisnn.utils import chunk_slices, require_file


def test_chunk_slices_cover_range_exactly():
    slices = list(chunk_slices(10, 4))
    assert slices == [slice(0, 4), slice(4, 8), slice(8, 10)]
    assert list(chunk_slices(0, 4)) == []


def test_write_json_atomic_writes_indented_json(tmp_path: Path):
    data = {"b": 1, "a": [1.5, "x"]}
    target = tmp_path / "sub" / "record.json"
    write_json_atomic(target, data)
    assert target.read_text(encoding="utf-8") == json.dumps(data, indent=2, sort_keys=True) + "\n"
    assert not (target.parent / f".{target.name}.tmp").exists()
    write_json_atomic(target, data, sort_keys=False)
    assert target.read_text(encoding="utf-8") == json.dumps(data, indent=2) + "\n"
    assert read_json(target) == data


def test_read_json_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "absent.json")


def test_require_file(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError):
        require_file(empty, "test file")
    full = tmp_path / "full"
    full.write_bytes(b"x")
    require_file(full, "test file")
