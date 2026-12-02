"""Vector NN results (channels ``<name>_x``, ``_y``, ``_z``) grouped per position."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from seisnn.io.results import Forces


@dataclass
class VectorForces:
    """Per-position vector arrays (n, 3, n_times) of one run."""

    time: np.ndarray
    names: list[str]
    positions: np.ndarray  # (n, 3)
    mass_kg: float
    terms: dict[str, np.ndarray]  # dipole, bulk, surface_cavern, surface_z1, local_displacement

    @property
    def count(self) -> int:
        return self.positions.shape[0]


def vector_view(forces: Forces) -> VectorForces:
    """Group the ``_x``, ``_y``, ``_z`` channels of a vector NN result per position."""
    names = forces.names
    if len(names) % 3 or any(not names[3 * i + k].endswith(f"_{axis}")
                             for i in range(len(names) // 3) for k, axis in enumerate("xyz")):
        raise ValueError("expected channels <name>_x, <name>_y, <name>_z per position")
    n_times = forces.time.size
    terms = {"dipole": forces.dipole, "bulk": forces.bulk, **forces.extra}
    return VectorForces(
        time=forces.time,
        names=[name[:-2] for name in names[::3]],
        positions=forces.positions[::3],
        mass_kg=float(forces.mass_kg[0]),
        terms={key: np.asarray(value).reshape(-1, 3, n_times) for key, value in terms.items()},
    )
