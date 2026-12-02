"""JSON helpers: read a file, write one atomically."""

from __future__ import annotations

import json
from pathlib import Path


def read_json(path: Path) -> dict:
    """Read a JSON file; raise ``FileNotFoundError`` if it does not exist."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_atomic(path: Path, data: dict, *, sort_keys: bool = True) -> None:
    """Write ``data`` as indented JSON via a hidden temporary file and rename.

    ``sort_keys`` sorts the keys of every object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=sort_keys) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
