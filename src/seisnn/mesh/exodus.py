"""Exodus export of all-hex Gmsh meshes for the Salvus reader."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def add_salvus_coordinate_variables(exodus_file: Path) -> None:
    """Add coordinate aliases required by the Salvus Exodus reader."""
    import netCDF4

    with netCDF4.Dataset(exodus_file, "a") as dataset:
        if "coord" not in dataset.variables:
            return
        coordinates = dataset.variables["coord"][:]
        for index, name in enumerate(("coordx", "coordy", "coordz")):
            if index < coordinates.shape[0] and name not in dataset.variables:
                variable = dataset.createVariable(
                    name, coordinates.dtype, ("num_nodes",)
                )
                variable[:] = coordinates[index]


def write_hex_exodus(*, gmsh_file: Path, exodus_file: Path) -> int:
    """Extract first-order hexahedra and write a Salvus-readable Exodus file."""
    import meshio

    source = meshio.read(gmsh_file)
    volume_types = {
        cell.type
        for cell in source.cells
        if cell.type.startswith(("tetra", "hexahedron", "wedge", "pyramid"))
    }
    unsupported = sorted(volume_types - {"hexahedron"})
    if unsupported:
        raise ValueError(
            "Salvus supports only first-order hexahedra for a 3-D Exodus "
            f"import, but {gmsh_file} contains {unsupported}. Generate the "
            "mesh with seisnn.mesh.gmsh_box so Gmsh's tetra-to-hex subdivision runs "
            "before conversion."
        )
    hex_blocks = [
        cell.data for cell in source.cells if cell.type == "hexahedron"
    ]
    if not hex_blocks:
        raise ValueError(f"No first-order hexahedra found in {gmsh_file}")
    hexes = np.vstack(hex_blocks)
    exodus_file.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(
        exodus_file,
        meshio.Mesh(points=source.points, cells=[("hexahedron", hexes)]),
        file_format="exodus",
    )
    add_salvus_coordinate_variables(exodus_file)
    return len(hexes)
