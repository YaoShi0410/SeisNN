"""Shared pytest configuration for SeisNN."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from helpers import REPO_ROOT

# Never let Matplotlib write its cache into the repository or the home directory.
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="seisnn-mpl-"))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT
