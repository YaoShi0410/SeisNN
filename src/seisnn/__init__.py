"""SeisNN: seismic Newtonian noise from spectral-element wavefields.

The kernel (this namespace) needs neither Salvus nor Gmsh::

    with seisnn.open_volume(volume_file, mesh_file, meta_file) as vol:
        forces = seisnn.nn_forces(vol, positions=[[0, 0, -2000]], directions=[[1, 0, 0]], mass=211.0,
                                  outer_radius=2000.0, near_field=seisnn.Affine(inner_radius=10.0))
    seisnn.save_forces("results.h5", forces)

Optional toolboxes: :mod:`seisnn.meshing` (Gmsh, Cubit, Salvus meshes),
:mod:`seisnn.cluster` (Slurm jobs over ssh), :mod:`seisnn.plotting`,
:mod:`seisnn.analysis`. Importing ``seisnn`` never imports ``salvus``.
"""

__version__ = "0.2.0"

from seisnn.compute import GateFailed, near_field_check, nn_check, nn_force_vectors, nn_forces, roi_mask
from seisnn.io.results import Forces, load_forces, save_forces
from seisnn.options import Affine, Cuboid, Gated, Shell, Sphere, cavity, near_field
from seisnn.volume import Volume, open_volume

__all__ = [
    "Affine", "Cuboid", "Forces", "GateFailed", "Gated", "Shell", "Sphere", "Volume", "cavity",
    "load_forces", "near_field", "near_field_check", "nn_check", "nn_force_vectors", "nn_forces",
    "open_volume", "roi_mask", "save_forces",
]
