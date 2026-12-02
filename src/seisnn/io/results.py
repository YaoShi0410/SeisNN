"""NN force results: :class:`Forces` and the ``results.h5`` format (:func:`save_forces`, :func:`load_forces`)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

RESULTS_SCHEMA_VERSION = 1


@dataclass
class Forces:
    """NN forces [N] along each test-mass orientation, for a 1 N source.

    ``dipole`` is the total NN inside the integration sphere; ``bulk`` is the
    compression-only term. ``extra`` holds optional arrays of the same shape
    (``local_displacement`` [m], ``dipole_incident``, ``bulk_incident``).
    """

    time: np.ndarray
    dipole: np.ndarray
    bulk: np.ndarray
    names: list[str]
    positions: np.ndarray
    orientations: np.ndarray
    mass_kg: np.ndarray
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time = np.asarray(self.time, dtype=np.float64)
        self.dipole = np.atleast_2d(np.asarray(self.dipole, dtype=np.float64))
        self.bulk = np.atleast_2d(np.asarray(self.bulk, dtype=np.float64))
        self.positions = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        self.orientations = np.asarray(self.orientations, dtype=np.float64).reshape(-1, 3)
        self.mass_kg = np.broadcast_to(
            np.asarray(self.mass_kg, dtype=np.float64), (self.dipole.shape[0],)
        ).copy()
        shape = self.dipole.shape
        if self.bulk.shape != shape:
            raise ValueError(f"bulk shape {self.bulk.shape} != dipole shape {shape}")
        if self.time.shape != (shape[1],):
            raise ValueError(f"time has {self.time.shape}, expected ({shape[1]},)")
        n_masses = shape[0]
        if len(self.names) != n_masses or self.positions.shape != (n_masses, 3):
            raise ValueError("test-mass names/positions do not match the force arrays")
        if self.orientations.shape != (n_masses, 3):
            raise ValueError("test-mass orientations do not match the force arrays")
        for name, array in list(self.extra.items()):
            array = np.atleast_2d(np.asarray(array, dtype=np.float64))
            if array.shape != shape:
                raise ValueError(f"extra array {name!r} has shape {array.shape}, expected {shape}")
            self.extra[name] = array


def _attr_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    if value is None:
        return "null"
    return value


def write_results(path: Path, forces: Forces) -> None:
    """Write ``forces`` to a new ``results.h5`` (atomic; refuses to overwrite)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    try:
        with h5py.File(temporary, "w") as handle:
            handle.attrs["schema_version"] = RESULTS_SCHEMA_VERSION
            handle.attrs["units"] = "SI"
            handle.attrs["source_normalization"] = "1 N"
            handle.attrs["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for key, value in forces.attrs.items():
                handle.attrs[key] = _attr_value(value)
            handle.create_dataset("time", data=forces.time)
            group = handle.create_group("forces")
            group.create_dataset("dipole", data=forces.dipole)
            group.create_dataset("bulk", data=forces.bulk)
            for name, array in forces.extra.items():
                group.create_dataset(name, data=array)
            masses = handle.create_group("test_masses")
            masses.create_dataset("name", data=np.asarray(forces.names, dtype=object),
                                  dtype=h5py.string_dtype())
            masses.create_dataset("position_m", data=forces.positions)
            masses.create_dataset("orientation", data=forces.orientations)
            masses.create_dataset("mass_kg", data=forces.mass_kg)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_results(path: Path) -> Forces:
    """Read a ``results.h5`` written by :func:`write_results`."""
    with h5py.File(path, "r") as handle:
        group = handle["forces"]
        extra = {name: group[name][()] for name in group if name not in ("dipole", "bulk")}
        masses = handle["test_masses"]
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in masses["name"][()]]
        attrs = {key: (value.decode() if isinstance(value, bytes) else value)
                 for key, value in handle.attrs.items()}
        return Forces(
            time=handle["time"][()],
            dipole=group["dipole"][()],
            bulk=group["bulk"][()],
            names=names,
            positions=masses["position_m"][()],
            orientations=masses["orientation"][()],
            mass_kg=masses["mass_kg"][()],
            extra=extra,
            attrs=attrs,
        )


def save_forces(path: Path, forces: Forces, *, config: dict | None = None, inputs=None) -> Path:
    """Write ``forces`` to a new ``results.h5`` (atomic; refuses to overwrite an existing file).

    Also stored: ``config`` (the settings that produced the run, as JSON), the git
    commit of the code, the environment, and a record (path, size, sha256 up to
    2 GB) of every input file: ``inputs`` (name -> path), by default the files of
    the volume the forces came from.
    """
    from seisnn.io.provenance import environment, file_record, git_state

    path = Path(path)
    attrs = dict(forces.attrs)
    if inputs is None:
        inputs = attrs.get("inputs", {})
        if isinstance(inputs, str):
            inputs = json.loads(inputs)
    records = {name: file_record(Path(value)) for name, value in dict(inputs).items() if Path(value).is_file()}
    attrs["inputs"] = records
    attrs["provenance"] = {**git_state(Path.cwd()), **environment()}
    if config is not None:
        attrs["config"] = config
    write_results(path, Forces(time=forces.time, dipole=forces.dipole, bulk=forces.bulk, names=forces.names,
                               positions=forces.positions, orientations=forces.orientations,
                               mass_kg=forces.mass_kg, extra=forces.extra, attrs=attrs))
    return path


def load_forces(path: Path) -> Forces:
    """Read a ``results.h5``; JSON attributes (``config``, ``diagnostics``, ...) come back as dicts and lists."""
    forces = read_results(path)
    for key, value in list(forces.attrs.items()):
        if isinstance(value, str) and value[:1] in "{[":
            try:
                forces.attrs[key] = json.loads(value)
            except ValueError:
                pass
    return forces
