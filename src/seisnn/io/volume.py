"""Salvus volume output (HDF5) access without importing salvus.

Layout written by Salvus 2026.5 (checked on the stored volumes):
``coordinates_ELASTIC`` (element, point, 3) float64 and
``volume/displacement`` (time, element, component, storage point) float32,
where the storage dimension (128) is padded beyond the (order + 1)^3 = 125
physical GLL points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from seisnn.utils import require_file


def validate_volume_layout(
    volume: h5py.File,
) -> tuple[h5py.Dataset, np.ndarray]:
    """Return ``(displacement dataset, float64 coordinates)`` after layout checks."""
    required = (
        "coordinates_ELASTIC",
        "volume/displacement",
    )
    missing = [name for name in required if name not in volume]
    if missing:
        raise ValueError("Volume output is missing: " + ", ".join(missing))
    coordinates = np.asarray(volume["coordinates_ELASTIC"], dtype=np.float64)
    displacement = volume["volume/displacement"]
    if displacement.ndim != 4:
        raise ValueError("Displacement must have (time, element, component, point)")
    if displacement.shape[2] != 3:
        raise ValueError("Expected three displacement components")
    if coordinates.shape[0] != displacement.shape[1]:
        raise ValueError("Coordinate and wavefield element counts differ")
    if displacement.shape[3] < coordinates.shape[1]:
        raise ValueError("Wavefield point storage is shorter than coordinates")
    return displacement, coordinates


def validate_hdf5(path: Path, description: str) -> None:
    """Raise ``RuntimeError`` if ``path`` is missing, empty, unreadable or has no root objects."""
    require_file(path, description)
    try:
        with h5py.File(path, "r") as handle:
            if not list(handle.keys()):
                raise RuntimeError(f"{description} has no root objects: {path}")
    except OSError as exc:
        raise RuntimeError(f"Unreadable or incomplete {description}: {path}") from exc


@dataclass(frozen=True)
class VolumeHeader:
    """Shape summary of a volume output (no wavefield data read)."""

    path: Path
    n_times: int
    n_elements: int
    points_per_element: int
    storage_points: int
    salvus_version: str | None


def read_volume_header(path: Path) -> VolumeHeader:
    """Validate the layout of ``path`` and return its shapes (coordinates are read, displacement is not)."""
    with h5py.File(path, "r") as volume:
        displacement, coordinates = validate_volume_layout(volume)
        version = volume.attrs.get("salvus_version")
        if isinstance(version, bytes):
            version = version.decode()
        return VolumeHeader(
            path=Path(path),
            n_times=int(displacement.shape[0]),
            n_elements=int(displacement.shape[1]),
            points_per_element=int(coordinates.shape[1]),
            storage_points=int(displacement.shape[3]),
            salvus_version=None if version is None else str(version),
        )
