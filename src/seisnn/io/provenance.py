"""Provenance records: code version, environment and input checksums of a run."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import seisnn


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(start: Path) -> dict:
    """Commit and dirty flag of the git repository containing ``start`` (if any)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=start, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=start,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def environment() -> dict:
    import h5py
    import numpy

    return {
        "seisnn_version": seisnn.__version__,
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "h5py": h5py.__version__,
        "host": platform.node(),
        "platform": platform.platform(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def file_record(path: Path, *, hash_limit_bytes: int = 2_000_000_000) -> dict:
    """Path, size and (for files up to ``hash_limit_bytes``) sha256 of an input file."""
    path = Path(path).resolve()
    size = path.stat().st_size
    record = {"path": str(path), "size_bytes": size}
    record["sha256"] = sha256_file(path) if size <= hash_limit_bytes else None
    return record


def provenance(*, command: list[str] | None, inputs: dict[str, Path], repo_path: Path) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        **git_state(repo_path),
        **environment(),
        "inputs": {name: file_record(path) for name, path in inputs.items()},
    }
