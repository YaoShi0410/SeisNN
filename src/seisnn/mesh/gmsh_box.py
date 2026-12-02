"""All-hex mesh of a homogeneous box with Gmsh.

A tetrahedral precursor at twice the target size is generated and optimized
(Netgen), then ``Mesh.SubdivisionAlgorithm = 2`` splits every tetrahedron into
four conforming first-order hexahedra. The six exterior faces become physical
groups ``x0 x1 y0 y1 z0 z1`` (IDs 101-106).
"""

from __future__ import annotations

import math
from pathlib import Path

from seisnn.mesh.quality import write_gmsh_mesh_properties

FACE_IDS = {"x0": 101, "x1": 102, "y0": 103, "y1": 104, "z0": 105, "z1": 106}


def classify_surface(gmsh, tag: int, lower, upper) -> str:
    """Classify an exterior OCC surface of the box from its centre of mass."""
    x, y, z = gmsh.model.occ.getCenterOfMass(2, tag)
    scale = max(float(upper[0]) - float(lower[0]),
                float(upper[1]) - float(lower[1]),
                float(upper[2]) - float(lower[2]))
    tol = 1.0e-8 * scale
    for name, coordinate, target in (
        ("x0", x, lower[0]), ("x1", x, upper[0]),
        ("y0", y, lower[1]), ("y1", y, upper[1]),
        ("z0", z, lower[2]), ("z1", z, upper[2]),
    ):
        if math.isclose(coordinate, float(target), abs_tol=tol):
            return name
    raise ValueError(f"Could not classify exterior surface {tag}")


def build_box_mesh(
    *,
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    target_size: float,
    algorithm_3d: int,
    subdivision_algorithm: int,
    mesh_file: Path,
    properties_file: Path,
) -> dict:
    """Write the all-hex Gmsh mesh and its quality report; return counts."""
    import gmsh

    for axis in range(3):
        if float(lower[axis]) >= float(upper[axis]):
            raise ValueError("domain lower bounds must be below the upper bounds")
    # The all-hex subdivision splits every precursor edge. Generate the
    # tetrahedral precursor at twice the requested final size.
    precursor_size = 2.0 * target_size
    mesh_file.parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm_3d)
        gmsh.option.setNumber("Mesh.MeshSizeMin", precursor_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", precursor_size)
        gmsh.model.add("homo_3d")
        volume = gmsh.model.occ.addBox(
            lower[0], lower[1], lower[2],
            upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2],
        )
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [volume], 1, "crust")

        groups: dict[str, list[int]] = {}
        for dim, tag in gmsh.model.getBoundary([(3, volume)], oriented=False):
            if dim == 2:
                groups.setdefault(classify_surface(gmsh, tag, lower, upper), []).append(tag)
        for name, tags in groups.items():
            gmsh.model.addPhysicalGroup(2, tags, FACE_IDS[name], name)

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")
        precursor_types, precursor_tags, _ = gmsh.model.mesh.getElements(3)
        precursor_names = [
            gmsh.model.mesh.getElementProperties(element_type)[0]
            for element_type in precursor_types
        ]
        if not precursor_names or any(
            "Tetrahedron 4" not in name for name in precursor_names
        ):
            raise ValueError(
                "Expected an all-tetrahedral precursor mesh; found "
                f"{precursor_names}"
            )
        precursor_count = sum(len(tags) for tags in precursor_tags)

        # SubdivisionAlgorithm=2 converts each optimized linear tetrahedron
        # into four conforming linear hexahedra.
        if int(subdivision_algorithm) != 2:
            raise ValueError("mesh.subdivision_algorithm must be 2 (all hexahedra).")
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", int(subdivision_algorithm))
        gmsh.model.mesh.refine()
        element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
        element_names = [
            gmsh.model.mesh.getElementProperties(element_type)[0]
            for element_type in element_types
        ]
        if not element_names or any(
            "Hexahedron 8" not in name for name in element_names
        ):
            raise ValueError(
                "Gmsh tetra-to-hex subdivision left unsupported 3-D "
                f"elements: {element_names}"
            )
        final_count = sum(len(tags) for tags in element_tags)
        gmsh.write(str(mesh_file))
        report = write_gmsh_mesh_properties(
            gmsh=gmsh,
            mesh_file=mesh_file,
            properties_file=properties_file,
        )
    finally:
        gmsh.finalize()
    return {
        "precursor_tetrahedra": int(precursor_count),
        "hexahedra": int(final_count),
        "target_size_m": float(target_size),
        "quality_warnings": len(report["validation"]["warnings"]),
    }
