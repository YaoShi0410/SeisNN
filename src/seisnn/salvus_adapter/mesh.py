"""Exodus -> Salvus mesh with side sets, material fields and attenuation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seisnn.mesh.materials import material_properties


def assign_material_fields(*, mesh, material: dict, attenuation: bool) -> tuple[float, float, float, float | None, float | None]:
    """Attach elastic and converted attenuation fields expected by Salvus (one material).

    QKAPPA and QMU are attached only with ``attenuation``.
    """
    vp, vs, rho, qkappa, qmu = material_properties(material, attenuation=attenuation)
    mesh.attach_field("fluid", np.zeros(mesh.nelem, dtype=bool))
    fields = [("VP", vp), ("VS", vs), ("RHO", rho)]
    if attenuation:
        fields += [("QKAPPA", qkappa), ("QMU", qmu)]
    for name, value in fields:
        mesh.attach_field(
            name, np.full(mesh.connectivity.shape, value, dtype=np.float64)
        )
    return vp, vs, rho, qkappa, qmu


def layer_interfaces(materials: list[dict]) -> list[float]:
    """Depths z [m] of the material interfaces, top to bottom: ``top_z`` of every layer but the first."""
    return [float(material["top_z"]) for material in materials[1:]]


def assign_layered_material_fields(*, mesh, materials: list[dict], attenuation: bool) -> dict[str, int]:
    """Attach the fields of horizontal layers (listed top to bottom), each element by the depth of its centroid."""
    names = ["VP", "VS", "RHO"] + (["QKAPPA", "QMU"] if attenuation else [])
    mesh.attach_field("fluid", np.zeros(mesh.nelem, dtype=bool))
    for name in names:
        mesh.attach_field(name, np.zeros(mesh.connectivity.shape, dtype=np.float64))
    z = np.asarray(mesh.get_element_centroid(), dtype=float)[:, 2]
    bounds = [np.inf, *layer_interfaces(materials), -np.inf]
    counts = {}
    for material, top, bottom in zip(materials, bounds, bounds[1:]):
        mask = (z < top) & (z > bottom)
        if not mask.any():
            raise ValueError(f"no elements in layer {material['name']!r}")
        values = material_properties(material, attenuation=attenuation)
        for name, value in zip(names, values):
            mesh.elemental_fields[name][mask, :] = value
        counts[material["name"]] = int(mask.sum())
    if sum(counts.values()) != mesh.nelem:
        raise ValueError("elements on a layer interface could not be assigned to a layer")
    return counts


def attach_linear_solids(*, mesh, frequency: float, reference_frequency: float, sn):
    """Fit and attach Salvus standard-linear-solid attenuation metadata.

    ``frequency``: the highest frequency of the fit (the mesh frequency);
    ``reference_frequency``: where the velocities are given.
    """
    from salvus.project.meshing import _attach_linear_solids

    mesh = _attach_linear_solids(
        mesh=mesh,
        mf=float(frequency),
        ls=sn.LinearSolids(reference_frequency=float(reference_frequency)),
    )
    required = {"nr_lin_solids", "f_min", "f_max", "f_ref"}
    missing = required - set(mesh.global_variables)
    if missing:
        raise ValueError(
            "Linear-solid metadata is incomplete: " + ", ".join(sorted(missing))
        )
    count = int(mesh.global_variables["nr_lin_solids"])
    coefficient_keys = {
        key
        for index in range(count)
        for key in (f"w_{index}", f"y_{index}")
    }
    missing_coefficients = coefficient_keys - set(mesh.global_variables)
    if missing_coefficients:
        raise ValueError(
            "Linear-solid coefficients are incomplete: "
            + ", ".join(sorted(missing_coefficients))
        )
    return mesh, count


def convert_to_salvus(*, exodus_file: Path, salvus_file: Path, materials: list[dict], sphere=None,
                      attenuation: dict | None = None) -> dict:
    """Read the all-hex Exodus mesh, add side sets, fields and attenuation, write the Salvus HDF5 mesh.

    ``sphere`` (centre, radius): side set ``cavern`` on the cavity wall. ``attenuation``:
    ``{frequency, reference_frequency}`` of the linear-solid fit, or None (elastic).
    """
    import salvus.namespace as sn

    mesh = sn.UnstructuredMesh.from_exodus(
        str(exodus_file), attach_element_block_indices=True
    )
    mesh.find_side_sets_enclosing(mode="cartesian")
    if sphere is not None or len(materials) > 1:
        return _convert_model(mesh=mesh, materials=materials, sphere=sphere, attenuation=attenuation, sn=sn,
                              salvus_file=salvus_file)
    vp, vs, rho, qkappa, qmu = assign_material_fields(mesh=mesh, material=materials[0],
                                                      attenuation=attenuation is not None)
    linear_solid_count = 0
    if attenuation is not None:
        mesh, linear_solid_count = attach_linear_solids(mesh=mesh, sn=sn, **attenuation)
    issues = mesh.qc_test()
    salvus_file.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_h5(str(salvus_file), overwrite=True)
    return {
        "elements": int(mesh.nelem),
        "vp_m_s": vp, "vs_m_s": vs, "rho_kg_m3": rho, "qkappa": qkappa, "qmu": qmu,
        "linear_solids": int(linear_solid_count),
        "side_sets": sorted(map(str, mesh.side_sets)),
        "qc_issues": sorted(map(str, issues)) if issues else [],
    }


def _convert_model(*, mesh, materials, sphere, attenuation, sn, salvus_file: Path) -> dict:
    """Spherical cavity (side set ``cavern``) and/or horizontal layers."""
    summary: dict = {}
    if sphere is not None:
        center, radius = np.asarray(sphere[0], dtype=float), float(sphere[1])
        mesh.find_side_sets_generic(
            name="cavern",
            distance=lambda points: np.linalg.norm(points - center, axis=-1) - radius,
            tolerance=max(1.0e-6, radius * 1.0e-6),
            attach_side_set=True,
        )
        summary["cavern_facets"] = int(len(mesh.side_sets["cavern"][0]))
    summary["layer_elements"] = assign_layered_material_fields(mesh=mesh, materials=materials,
                                                               attenuation=attenuation is not None)
    linear_solid_count = 0
    if attenuation is not None:
        mesh, linear_solid_count = attach_linear_solids(mesh=mesh, sn=sn, **attenuation)
    issues = mesh.qc_test()
    salvus_file.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_h5(str(salvus_file), overwrite=True)
    summary.update(
        elements=int(mesh.nelem),
        linear_solids=int(linear_solid_count),
        side_sets=sorted(map(str, mesh.side_sets)),
        qc_issues=sorted(map(str, issues)) if issues else [],
    )
    return summary
