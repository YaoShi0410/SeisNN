"""Small generic helpers: chunked ranges, file and command checks."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterator


def chunk_slices(size: int, chunk_size: int) -> Iterator[slice]:
    """Yield consecutive slices of at most ``chunk_size`` covering ``range(size)``."""
    for start in range(0, size, chunk_size):
        yield slice(start, min(start + chunk_size, size))


def require_file(path: Path, description: str) -> None:
    """Raise ``RuntimeError`` if ``path`` is missing or empty."""
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty {description}: {path}")


def require_command(name: str) -> None:
    """Raise ``FileNotFoundError`` if the executable ``name`` is not on PATH."""
    if shutil.which(name) is None:
        raise FileNotFoundError(f"Required transfer command is missing: {name}")


def run_command(command: list[str]) -> None:
    """Print and run ``command``; raise ``CalledProcessError`` on failure."""
    print("Running: " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def jsonable(value):
    """``value`` with numpy arrays and scalars (also inside dicts, lists, tuples) turned into plain Python."""
    import numpy as np

    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value
