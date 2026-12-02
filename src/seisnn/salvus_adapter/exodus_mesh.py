"""Imported all-hex Exodus mesh around a mesh cavity -> Salvus HDF5 (:func:`seisnn.meshing.exodus_mesh`).

1. Inspect and check the Exodus file (:mod:`seisnn.mesh.exodus_import`); copy a
   NetCDF-3 file to NetCDF-4 for the Salvus reader.
2. Read it with Salvus (element block IDs attached as ``element_block_index``) and
   check that elements, nodes and centroids are unchanged and every Jacobian is positive.
3. With ``fill_block``: ``fill`` "void" removes that block,
   "crust" keeps it as rock. Both fills give the same rock elements.
4. Side sets x0 ... z1 from the domain box; all other exterior faces form the
   cavern side set (``side_set``). With a fill block every cavern
   face must lie on the fill block; a crust fill has no cavern faces.
5. Material fields, attenuation, Salvus HDF5, quality report.

Any failed check raises ``ValueError`` after the report is written.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seisnn.io.jsonio import write_json_atomic
from seisnn.mesh.exodus_import import check_inspection, inspect_exodus, write_netcdf4_copy
from seisnn.mesh.quality import TENSOR_TO_GMSH, hex8_quality_report
from seisnn.salvus_adapter.mesh import assign_material_fields, attach_linear_solids


def _node_keys(points: np.ndarray, tolerance: float) -> set[tuple[int, int, int]]:
    return {tuple(row) for row in np.rint(np.asarray(points).reshape(-1, 3) / tolerance).astype(np.int64)}


def build_exodus_mesh(*, exodus_file: Path, salvus_file: Path, properties_file: Path, lower, upper,
                      material: dict, attenuation: dict | None, fill_block: int | None, fill: str,
                      side_set: str, side_set_ids: dict, expected: dict, tolerance: float) -> dict:
    """Build, check and write the Salvus mesh from ``exodus_file`` (see the module docstring)."""
    import salvus.namespace as sn

    side_set_ids = {int(key): str(value) for key, value in side_set_ids.items()}
    raw = inspect_exodus(exodus_file)
    inspection, failures = check_inspection(
        raw, expected=expected, side_set_ids=side_set_ids, lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float), tolerance=tolerance, fill_block=fill_block,
    )
    report: dict = {"builder": "exodus_import", "source_exodus": str(exodus_file), "exodus": inspection}
    if failures:
        write_json_atomic(properties_file, {**report, "failures": failures})
        raise ValueError("Exodus checks failed: " + "; ".join(failures))

    reader_file = exodus_file
    if not raw["data_model"].startswith("NETCDF4"):
        reader_file = salvus_file.with_name("mesh_netcdf4.e")
        write_netcdf4_copy(exodus_file, reader_file)
    mesh = sn.UnstructuredMesh.from_exodus(str(reader_file), attach_element_block_indices=True)
    if reader_file != exodus_file:
        reader_file.unlink()

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    coordinates, connectivity = raw["coordinates"], raw["connectivity"]
    require(mesh.nelem == connectivity.shape[0] and mesh.npoint == coordinates.shape[0],
            "Salvus element and point counts equal the Exodus file")
    require(np.array_equal(np.sort(mesh.connectivity, axis=1), np.sort(connectivity, axis=1)),
            "each Salvus element uses the same 8 Exodus nodes")
    centroid_error = float(np.max(np.abs(np.asarray(mesh.get_element_centroid(), dtype=np.float64)
                                         - coordinates[connectivity].mean(axis=1))))
    require(centroid_error <= tolerance, f"element centroids match the Exodus order (max diff {centroid_error:.3e} m)")
    determinant = float(np.min(mesh.compute_determinants()))
    require(determinant > 0.0, f"Jacobian determinants positive at all nodes (min {determinant:.6g})")
    block_index = np.rint(np.asarray(mesh.elemental_fields["element_block_index"], dtype=np.float64)
                          .reshape(mesh.nelem, -1)[:, 0]).astype(int)
    require(sorted(np.unique(block_index).tolist()) == sorted(block["id"] for block in raw["blocks"]),
            "element_block_index holds the Exodus block IDs")

    fill_report = {"block": fill_block, "fill": fill}
    fill_nodes: set = set()
    if fill_block is not None:
        in_fill = block_index == int(fill_block)
        fill_report["elements"] = int(in_fill.sum())
        fill_nodes = _node_keys(mesh.points[mesh.connectivity[in_fill]], tolerance)
        if fill == "void":
            mesh = mesh.apply_element_mask(~in_fill)
    mesh.side_sets.clear()  # unnamed Exodus side sets collide on import; rebuild them from the geometry
    mesh.find_side_sets_enclosing(mode="cartesian", tolerance=tolerance)
    remainder = mesh.side_sets.pop("remainder_side_set", None)
    wall_faces = 0 if remainder is None else int(len(remainder[0]))
    if fill == "void":
        require(wall_faces > 0, "the void cavern has wall faces")
        if wall_faces:
            mesh.create_side_set(side_set_name=side_set, element_indices=remainder[0],
                                 side_indices=remainder[1])
            if fill_block is not None:
                nodes, _ = mesh.get_side_set_facet_nodes(side_set)
                require(_node_keys(nodes, tolerance) <= fill_nodes, "every cavern wall face lies on the fill block")
            named = {name: set_id for set_id, name in side_set_ids.items()}
            if named.get(side_set) in raw["side_sets"]:
                expected_faces = raw["side_sets"][named[side_set]]
                require(wall_faces == expected_faces,
                        f"cavern faces {wall_faces} equal the Exodus side set ({expected_faces})")
    else:
        require(wall_faces == 0, f"the crust-filled mesh has no faces besides the box ({wall_faces} found)")
    fill_report["cavern_faces"] = wall_faces

    vp, vs, rho, qkappa, qmu = assign_material_fields(mesh=mesh, material=material,
                                                      attenuation=attenuation is not None)
    linear_solids = 0
    if attenuation is not None:
        mesh, linear_solids = attach_linear_solids(mesh=mesh, sn=sn, **attenuation)
    issues = mesh.qc_test()
    salvus_file.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_h5(str(salvus_file), overwrite=True)

    import h5py

    with h5py.File(salvus_file, "r") as handle:
        corners = np.asarray(handle["MODEL/coordinates"], dtype=np.float64)
    quality = hex8_quality_report(corners[:, TENSOR_TO_GMSH])
    side_sets = {str(name): len(mesh.get_side_set(name, allow_empty=True)) for name in mesh.side_sets}
    report.update(quality, fill=fill_report, side_sets=side_sets, max_centroid_difference_m=centroid_error,
                  minimum_node_determinant=determinant, failures=failures)
    write_json_atomic(properties_file, report)
    if quality["validation"]["non_positive_jacobian_count"]:
        failures.append(f"{quality['validation']['non_positive_jacobian_count']} elements have a non-positive Jacobian")
    if failures:
        raise ValueError("Exodus import checks failed: " + "; ".join(failures))
    return {
        "hexahedra": int(mesh.nelem),
        "fill": fill_report,
        "salvus": {
            "elements": int(mesh.nelem), "vp_m_s": vp, "vs_m_s": vs, "rho_kg_m3": rho,
            "qkappa": qkappa, "qmu": qmu, "linear_solids": int(linear_solids),
            "side_sets": sorted(side_sets), "qc_issues": sorted(map(str, issues)) if issues else [],
        },
        "quality": {name: quality["quality"][name]["statistics"]
                    for name in ("cubit_scaled_jacobian", "specfem3d_skewness", "minimum_edge_length_m")},
        "validation": quality["validation"],
    }
