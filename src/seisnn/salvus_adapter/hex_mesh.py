"""All-hex mesh around a cuboid cavity: structured box + Salvus local refinement (mesh builder ``refined_hex``).

1. A structured box of ``base_size_m`` elements over the domain.
2. One Salvus refinement step (factor 3, ``locally_refine_mesh_in_place``)
   per entry of ``refinement_margins_m``: every element within that distance
   of the cuboid is refined. After the last step the elements at the walls
   have ``wall_size_m`` and every wall lies on element faces.
3. ``fill: void`` removes the cuboid elements (side set ``cavern`` on the
   walls, traction-free); ``fill: crust`` keeps them as rock. Both fills give
   the same rock elements.
4. Side sets x0 ... z1, material fields, Salvus HDF5, quality report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seisnn.io.jsonio import write_json_atomic
from seisnn.mesh.quality import TENSOR_TO_GMSH, hex8_quality_report
from seisnn.salvus_adapter.mesh import assign_material_fields, attach_linear_solids


def _element_bounds(mesh) -> tuple[np.ndarray, np.ndarray]:
    corners = mesh.points[mesh.connectivity]
    return corners.min(axis=1), corners.max(axis=1)


def refine_around_cuboid(mesh, *, lower, upper, margins, refine):
    """Refine ``mesh`` in place once per margin; returns the element count after each step."""
    counts = []
    for margin in margins:
        element_lower, element_upper = _element_bounds(mesh)
        mask = np.all((element_upper > lower - margin) & (element_lower < upper + margin), axis=1)
        refine(mesh=mesh, mask=mask, refinement_type="unstable")
        counts.append(int(mesh.nelem))
    return counts


def cuboid_tiling(mesh, *, lower, upper, tolerance: float) -> tuple[np.ndarray, dict]:
    """Elements inside the cuboid and a check that they tile it exactly (no element crosses a wall)."""
    element_lower, element_upper = _element_bounds(mesh)
    centroids = 0.5 * (element_lower + element_upper)
    inside = np.all((centroids > lower) & (centroids < upper), axis=1)
    overlaps = np.all((element_upper > lower + tolerance) & (element_lower < upper - tolerance), axis=1)
    crossing = overlaps & ~np.all((element_lower >= lower - tolerance) & (element_upper <= upper + tolerance), axis=1)
    volume = float(np.sum(np.prod(element_upper[inside] - element_lower[inside], axis=1)))
    sizes = np.unique(np.round(element_upper[inside] - element_lower[inside], 9), axis=0)
    report = {
        "elements": int(inside.sum()),
        "volume_m3": volume,
        "expected_volume_m3": float(np.prod(upper - lower)),
        "elements_crossing_walls": int(crossing.sum()),
        "element_sizes_m": sizes.tolist(),
    }
    return inside, report


def build_refined_hex_mesh(*, lower_domain, upper_domain, cuboid, base_size: float, wall_size: float, margins,
                           material: dict, attenuation: dict | None, salvus_file: Path,
                           properties_file: Path) -> dict:
    """Build, check and write the mesh (see the module docstring); return a summary.

    ``cuboid``: a :class:`seisnn.Cuboid`; ``attenuation``: ``{frequency, reference_frequency}`` or None.
    """
    import salvus.namespace as sn
    from salvus.mesh.algorithms._generators.cartesian import generate_three_dimensional_box_xyz
    from salvus.mesh.algorithms.unstructured_mesh.refinements import locally_refine_mesh_in_place

    lower, upper = cuboid.lower, cuboid.upper
    axes = []
    for start, stop in zip(lower_domain, upper_domain):
        count = int(round((stop - start) / base_size))
        axes.append(start + base_size * np.arange(count + 1))
    mesh = generate_three_dimensional_box_xyz(*axes).get_unstructured_mesh()
    base_count = int(mesh.nelem)
    counts = refine_around_cuboid(mesh, lower=lower, upper=upper, margins=margins,
                                  refine=locally_refine_mesh_in_place)
    tolerance = 1.0e-6 * wall_size
    inside, tiling = cuboid_tiling(mesh, lower=lower, upper=upper, tolerance=tolerance)
    if tiling["elements_crossing_walls"] or not np.isclose(tiling["volume_m3"], tiling["expected_volume_m3"],
                                                            rtol=1e-9):
        raise ValueError(f"The refined mesh does not tile the cuboid exactly: {tiling}")
    if tiling["element_sizes_m"] != [[wall_size] * 3]:
        raise ValueError(f"Cuboid elements are not {wall_size} m cubes: {tiling['element_sizes_m']}")
    if cuboid.fill == "void":
        mesh = mesh.apply_element_mask(~inside)
    mesh.find_side_sets_enclosing(mode="cartesian")
    if cuboid.fill == "void":
        center, half = np.asarray(cuboid.center), 0.5 * np.asarray(cuboid.size)

        def wall_distance(points):
            return np.abs(np.max(np.abs(points - center) - half, axis=-1))

        mesh.find_side_sets_generic("cavern", distance=wall_distance, tolerance=tolerance)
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
    report = hex8_quality_report(corners[:, TENSOR_TO_GMSH])
    side_sets = {str(name): len(mesh.get_side_set(name, allow_empty=True)) for name in mesh.side_sets}
    report.update(
        builder="refined_hex",
        refinement={"base_size_m": base_size, "wall_size_m": wall_size,
                    "margins_m": list(margins),
                    "base_elements": base_count, "elements_after_level": counts},
        cuboid={**tiling, "fill": cuboid.fill, "lower_m": lower.tolist(), "upper_m": upper.tolist()},
        side_sets=side_sets,
    )
    write_json_atomic(properties_file, report)
    if report["validation"]["non_positive_jacobian_count"]:
        raise ValueError(f"{report['validation']['non_positive_jacobian_count']} elements have a non-positive Jacobian")
    return {
        "hexahedra": int(mesh.nelem),
        "target_size_m": float(base_size),
        "base_elements": base_count,
        "elements_after_level": counts,
        "cuboid": tiling,
        "salvus": {
            "elements": int(mesh.nelem), "vp_m_s": vp, "vs_m_s": vs, "rho_kg_m3": rho,
            "qkappa": qkappa, "qmu": qmu, "linear_solids": int(linear_solids),
            "side_sets": sorted(side_sets), "qc_issues": sorted(map(str, issues)) if issues else [],
        },
        "quality": {name: report["quality"][name]["statistics"]
                    for name in ("cubit_scaled_jacobian", "specfem3d_skewness", "minimum_edge_length_m")},
        "validation": report["validation"],
    }
