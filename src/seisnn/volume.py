"""A spectral-element wavefield on its native GLL points: :func:`open_volume`, :class:`Volume`.

The displacement stays on disk (Salvus HDF5) and is read in time chunks by the
NN functions. Geometry (quadrature weights, Jacobians) and density are computed
on first use for a set of elements and cached, so a check and a force
evaluation on the same volume share them.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from seisnn.io.meta import read_time_axis
from seisnn.io.volume import validate_volume_layout
from seisnn.nn.density import read_density_field
from seisnn.nn.geometry import native_gll_geometry


class Volume:
    """Displacement, GLL coordinates, density and times of one volume output.

    ``coordinates`` (elements, points, 3) [m]; ``displacement`` (times, elements,
    3, storage points) [m] for a 1 N source, an HDF5 dataset or an array whose
    storage dimension may be padded beyond ``points``; ``times`` [s].
    Use :func:`open_volume` for Salvus output and :meth:`from_arrays` otherwise.
    """

    def __init__(self, *, coordinates, displacement, times, density=None, mesh_file: Path | None = None,
                 files: dict | None = None, handle: h5py.File | None = None):
        self.coordinates = np.asarray(coordinates, dtype=np.float64)
        self.displacement = displacement
        self.times = np.asarray(times, dtype=np.float64)
        self.mesh_file = None if mesh_file is None else Path(mesh_file)
        self.files = dict(files or {})
        self._density = None if density is None else np.asarray(density, dtype=np.float64)
        if density is None and mesh_file is None:
            raise ValueError("a Volume needs a density array or the Salvus mesh file")
        if self._density is not None and self._density.shape != self.coordinates.shape[:2]:
            raise ValueError(f"density has shape {self._density.shape}, expected {self.coordinates.shape[:2]}")
        if self.times.shape != (int(displacement.shape[0]),):
            raise ValueError(f"{self.times.size} times for {displacement.shape[0]} displacement snapshots")
        self._handle = handle
        self._geometry: dict = {}
        self._densities: dict = {}

    @classmethod
    def from_arrays(cls, coordinates, displacement, density, times) -> "Volume":
        """A volume held in memory: shapes as in the class docstring, density (elements, points) [kg/m^3]."""
        displacement = np.asarray(displacement, dtype=np.float64)
        coordinates = np.asarray(coordinates, dtype=np.float64)
        if displacement.ndim != 4 or displacement.shape[2] != 3 or displacement.shape[1] != coordinates.shape[0]:
            raise ValueError("displacement must have the shape (times, elements, 3, points)")
        return cls(coordinates=coordinates, displacement=displacement, times=times, density=density)

    # ------------------------------------------------------------------ shapes

    @property
    def n_elements(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def points_per_element(self) -> int:
        return int(self.coordinates.shape[1])

    @property
    def n_times(self) -> int:
        return int(self.times.size)

    # -------------------------------------------------------- cached geometry

    @staticmethod
    def _key(elements) -> bytes | None:
        return None if elements is None else np.asarray(elements, dtype=np.int64).tobytes()

    def element_coordinates(self, elements=None) -> np.ndarray:
        return self.coordinates if elements is None else self.coordinates[np.asarray(elements)]

    def geometry(self, elements=None) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
        """``(weights dV [m^3], shape order, derivative matrix, inverse Jacobian)`` of ``elements`` (all if None)."""
        key = self._key(elements)
        if key not in self._geometry:
            self._geometry[key] = native_gll_geometry(self.element_coordinates(elements))
        return self._geometry[key]

    def density(self, elements=None) -> np.ndarray:
        """Density [kg/m^3] on the GLL points of ``elements`` (all if None)."""
        if self._density is not None:
            return self._density if elements is None else self._density[np.asarray(elements)]
        key = self._key(elements)
        if key not in self._densities:
            self._densities[key], _ = read_density_field(mesh_file=self.mesh_file,
                                                         volume_coordinates=self.element_coordinates(elements))
        return self._densities[key]

    def weights(self, elements=None) -> np.ndarray:
        """Quadrature weights dV [m^3] (elements, points)."""
        return self.geometry(elements)[0]

    # ------------------------------------------------------------- lifecycle

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "Volume":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        source = self.files.get("volume", "arrays")
        return (f"Volume({source}: {self.n_elements} elements x {self.points_per_element} GLL points, "
                f"{self.n_times} times)")


def open_volume(volume_file: Path, mesh_file: Path, meta_file: Path) -> Volume:
    """Open a Salvus volume output (HDF5) with its mesh (density) and ``meta.json`` (time axis).

    Use it as a context manager: the HDF5 file stays open until the block ends.
    """
    files = {"volume": Path(volume_file), "mesh": Path(mesh_file), "meta": Path(meta_file)}
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} file not found: {path}")
    handle = h5py.File(files["volume"], "r")
    try:
        displacement, coordinates = validate_volume_layout(handle)
        times = read_time_axis(files["meta"], int(displacement.shape[0]))
    except Exception:
        handle.close()
        raise
    return Volume(coordinates=coordinates, displacement=displacement, times=times, mesh_file=files["mesh"],
                  files=files, handle=handle)
