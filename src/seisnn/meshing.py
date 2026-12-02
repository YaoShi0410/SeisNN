"""Mesh builders (optional toolbox): Gmsh and Cubit all-hex meshes, Salvus meshes with materials.

Each builder writes its files into ``directory`` and returns a summary; every one
writes ``mesh_properties.json`` (Hex8 quality report). Materials are dicts
``{name, vp, vs, rho, qp, qs, top_z}`` (SI units), listed top to bottom; ``top_z``
is the top of every layer but the first. ``attenuation`` is
``{frequency, reference_frequency}`` of the Salvus linear-solid fit [Hz], or None
for an elastic model.

* :func:`box_mesh`: Gmsh box without cavity (``mesh.msh``, ``mesh.e``).
* :func:`layered_sphere_mesh`: Gmsh box with horizontal layers and an optional
  spherical cavity (``mesh.msh``, ``mesh.e``).
* :func:`cubit_sphere_mesh`: structured Cubit mesh around a spherical cavity, built
  on a remote host over ssh (``cubit_mesh.e``, ``mesh.e``).
* :func:`salvus_mesh`: Exodus -> Salvus HDF5 with side sets, materials and attenuation.
* :func:`cuboid_cavern_mesh`: Salvus box refined around a cuboid cavern (``mesh.h5``).
* :func:`exodus_mesh`: an imported all-hex Exodus mesh around a meshed cavern (e.g. Cubit/Sculpt), with the
  cavern interior as an optional element block that is removed (void) or kept as rock (crust).

Gmsh, Cubit and Salvus are imported only by the builders that need them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seisnn.mesh.materials import target_element_size
from seisnn.options import Cuboid, Sphere


def element_size(*, vs: float, frequency: float, elements_per_wavelength: float) -> float:
    """Element edge [m] = ``vs / (frequency * elements_per_wavelength)``."""
    return target_element_size(vs_m_s=float(vs), frequency_hz=float(frequency),
                               elements_per_wavelength=float(elements_per_wavelength))


def _directory(directory) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def box_mesh(*, lower, upper, element_size: float, directory, algorithm_3d: int = 10) -> dict:
    """All-hex box (Gmsh tetrahedra subdivided into hexahedra), side sets x0 ... z1.

    Writes ``mesh.msh``, ``mesh.e`` and ``mesh_properties.json`` in ``directory``.
    """
    from seisnn.mesh.exodus import write_hex_exodus
    from seisnn.mesh.gmsh_box import build_box_mesh

    directory = _directory(directory)
    summary = build_box_mesh(lower=tuple(map(float, lower)), upper=tuple(map(float, upper)),
                             target_size=float(element_size), algorithm_3d=int(algorithm_3d),
                             subdivision_algorithm=2, mesh_file=directory / "mesh.msh",
                             properties_file=directory / "mesh_properties.json")
    write_hex_exodus(gmsh_file=directory / "mesh.msh", exodus_file=directory / "mesh.e")
    return summary


def layered_sphere_mesh(*, lower, upper, materials: list[dict], frequency: float, elements_per_wavelength: float,
                        sphere: Sphere | None = None, wall_size: float | None = None,
                        precursor_size_factor: float = 2.0, growth_ratio: float | None = None,
                        interface_transition_elements: float | None = None, elements_across: int | None = None,
                        directory, algorithm_3d: int = 10) -> dict:
    """All-hex Gmsh box with horizontal layers and an optional spherical cavity.

    Each layer gets the wavelength size of its own Vs at ``frequency``; with
    ``elements_across`` a layer above the bottom one gets at most its thickness over
    that count. Around ``sphere`` the size is ``wall_size`` [m] at the wall and grows
    by ``growth_ratio``; below an interface it grows over
    ``interface_transition_elements``. Writes ``mesh.msh``, ``mesh.e`` and
    ``mesh_properties.json`` in ``directory``.
    """
    from seisnn.mesh.exodus import write_hex_exodus
    from seisnn.mesh.gmsh_model import Layer, Sphere as GmshSphere, build_layered_cavity_mesh

    upper = tuple(map(float, upper))
    lower = tuple(map(float, lower))
    tops = [upper[2], *[float(m["top_z"]) for m in materials[1:]], lower[2]]
    layers = []
    for index, material in enumerate(materials):
        size = element_size(vs=material["vs"], frequency=frequency, elements_per_wavelength=elements_per_wavelength)
        if elements_across and index < len(materials) - 1:
            size = min(size, (tops[index] - tops[index + 1]) / elements_across)
        layers.append(Layer(name=material["name"], top_z=tops[index], size=size))
    gmsh_sphere = None
    if sphere is not None:
        if wall_size is None or growth_ratio is None:
            raise ValueError("a Gmsh mesh around a sphere needs wall_size and growth_ratio")
        gmsh_sphere = GmshSphere(center=tuple(map(float, sphere.center)), radius=float(sphere.radius),
                                 boundary_size=float(wall_size), precursor_size_factor=float(precursor_size_factor))
    if len(materials) > 1 and interface_transition_elements is None:
        raise ValueError("a layered Gmsh mesh needs interface_transition_elements")
    directory = _directory(directory)
    summary = build_layered_cavity_mesh(
        lower=lower, upper=upper, layers=layers, sphere=gmsh_sphere, growth_ratio=growth_ratio,
        interface_transition_elements=interface_transition_elements, algorithm_3d=int(algorithm_3d),
        mesh_file=directory / "mesh.msh", properties_file=directory / "mesh_properties.json")
    write_hex_exodus(gmsh_file=directory / "mesh.msh", exodus_file=directory / "mesh.e")
    return summary


def cubit_sphere_mesh(*, lower, upper, sphere: Sphere, base_size: float, inner_half_width: float,
                      inner_intervals: int = 2, radial_intervals: int = 5, radial_bias: float = 2.0,
                      cavity_refinements: int = 1, refine_top_slab: bool = False, interfaces_z=(),
                      block_names=("crust",), host: str, executable: str, remote_dir: str, directory) -> dict:
    """Structured all-hex mesh around a spherical cavity, built by Coreform Cubit on ``host`` over ssh.

    A grid of ``base_size`` [m] elements, with an O-grid in the box of half-width
    ``inner_half_width`` around the cavity: ``inner_intervals`` elements per
    quarter edge, ``radial_intervals`` elements from the sphere to the box growing
    by ``radial_bias``, and ``cavity_refinements`` refinements (factor 3) of the
    O-grid region (with ``refine_top_slab``, of the slab from the surface down to
    the box bottom). ``interfaces_z`` and ``block_names`` (top to bottom) give the
    layers. Builds in ``remote_dir`` (writes on ``host``: the remote ``mesh.e`` is
    deleted afterwards) and writes ``cubit_mesh.e``, ``mesh.e`` (Salvus-readable)
    and ``mesh_properties.json`` in ``directory``.
    """
    from seisnn.mesh.cubit_remote import cubit_mesh_properties, run_cubit, write_salvus_exodus

    center = np.asarray(sphere.center, dtype=float)
    radius, half = float(sphere.radius), float(inner_half_width)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if half <= radius:
        raise ValueError("inner_half_width must exceed the cavity radius")
    if np.any(center - half <= lower) or np.any(center[:2] + half >= upper[:2]) or center[2] + half > upper[2]:
        raise ValueError("the inner box (cavity centre +- inner_half_width) must lie inside the domain")
    interfaces_z = [float(z) for z in interfaces_z]
    if any(center[2] - half < z < center[2] + half for z in interfaces_z):
        raise ValueError("the inner box must not cross a layer interface")
    if len(block_names) != len(interfaces_z) + 1:
        raise ValueError("block_names needs one name per layer (interfaces + 1)")
    parameters = {
        "lower": lower.tolist(), "upper": upper.tolist(), "center": center.tolist(), "radius": radius,
        "base_size": float(base_size), "inner_half_width": half, "inner_intervals": int(inner_intervals),
        "radial_intervals": int(radial_intervals), "radial_bias": float(radial_bias),
        "cavity_refinements": int(cavity_refinements),
        "refine_region_bottom": float(center[2] - half) if refine_top_slab else None,
        "interfaces": interfaces_z, "block_names": list(block_names),
    }
    directory = _directory(directory)
    build = run_cubit(parameters, host=host, executable=executable, remote_dir=remote_dir, local_dir=directory)
    write_salvus_exodus(cubit_file=directory / "cubit_mesh.e", exodus_file=directory / "mesh.e")
    summary = cubit_mesh_properties(exodus_file=directory / "mesh.e", center=center, radius=radius,
                                    properties_file=directory / "mesh_properties.json")
    summary["cubit"] = {"host": host, "remote_dir": remote_dir, "version": build["cubit_version"],
                        "elapsed_s": build["elapsed_s"], "counts": build["counts"],
                        "base_size_m": float(base_size), "native_quality": build["cubit_quality"]}
    return summary


def salvus_mesh(*, exodus_file, salvus_file, materials: list[dict], sphere: Sphere | None = None,
                attenuation: dict | None = None) -> dict:
    """Exodus all-hex mesh -> Salvus HDF5 (needs Salvus).

    Side sets x0 ... z1 on the box faces and ``cavern`` on the wall of ``sphere``;
    material fields per layer (by element centroid); with ``attenuation``, Qp/Qs ->
    Qkappa/Qmu and the linear-solid fit.
    """
    from seisnn.salvus_adapter.mesh import convert_to_salvus

    _check_materials(materials, attenuation)
    return convert_to_salvus(exodus_file=Path(exodus_file), salvus_file=Path(salvus_file), materials=materials,
                             sphere=None if sphere is None else (sphere.center, sphere.radius),
                             attenuation=attenuation)


def cuboid_cavern_mesh(*, lower, upper, cavity: Cuboid, base_size: float, wall_size: float, margins,
                       materials: list[dict], attenuation: dict | None = None, directory) -> dict:
    """Salvus all-hex box of ``base_size`` [m] elements, refined (factor 3 per entry of ``margins`` [m],
    outermost first) around a cuboid cavern to ``wall_size`` at its walls (needs Salvus).

    ``cavity.fill`` "void" removes the cuboid elements (side set ``cavern``); "crust"
    keeps them as rock. One material. Writes ``mesh.h5`` and ``mesh_properties.json``
    in ``directory``.
    """
    from seisnn.salvus_adapter.hex_mesh import build_refined_hex_mesh

    if len(materials) != 1:
        raise ValueError("cuboid_cavern_mesh supports one material")
    _check_materials(materials, attenuation)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    counts = (upper - lower) / float(base_size)
    if not np.allclose(counts, np.round(counts), rtol=0.0, atol=1e-9):
        raise ValueError(f"domain lengths {(upper - lower).tolist()} must be whole multiples of base_size")
    for bound in (cavity.lower, cavity.upper):
        steps = (bound - lower) / float(wall_size)
        if not np.allclose(steps, np.round(steps), rtol=0.0, atol=1e-9):
            raise ValueError("every cuboid wall must lie on the wall_size grid of the domain")
    if np.any(cavity.lower <= lower) or np.any(cavity.upper >= upper):
        raise ValueError("the cuboid cavity must lie inside the domain")
    directory = _directory(directory)
    return build_refined_hex_mesh(lower_domain=lower, upper_domain=upper, cuboid=cavity, base_size=float(base_size),
                                  wall_size=float(wall_size), margins=[float(m) for m in margins],
                                  material=materials[0], attenuation=attenuation, salvus_file=directory / "mesh.h5",
                                  properties_file=directory / "mesh_properties.json")


def exodus_mesh(*, exodus_file, lower, upper, materials: list[dict], attenuation: dict | None = None,
                fill_block: int | None = None, fill: str = "void", side_set: str = "cavern",
                side_set_ids: dict | None = None, expected: dict | None = None, tolerance: float = 1.0e-6,
                directory) -> dict:
    """Salvus mesh from an all-hex Exodus file around a meshed cavern (needs Salvus).

    Checks the file (HEX8 blocks, ``expected`` counts ``nodes``, ``elements``,
    ``element_blocks``, ``side_set_faces``; a name in ``side_set_ids`` for every
    Exodus side set; the bounding box equals ``lower``/``upper``) and the Salvus
    import (same elements and nodes, positive Jacobians). With ``fill_block`` (the
    Exodus element block of the cavern interior) ``fill`` "void" removes it and
    "crust" keeps it as rock: both meshes have the same rock elements. Side sets
    x0 ... z1 come from the box, ``side_set`` from every other exterior face. One
    material. Writes ``mesh.h5`` and ``mesh_properties.json`` in ``directory``;
    raises ``ValueError`` with the failed checks.
    """
    from seisnn.salvus_adapter.exodus_mesh import build_exodus_mesh

    if len(materials) != 1:
        raise ValueError("exodus_mesh supports one material")
    if fill not in ("void", "crust"):
        raise ValueError(f"fill must be 'void' or 'crust', got {fill!r}")
    if fill == "crust" and fill_block is None:
        raise ValueError("fill 'crust' needs fill_block (the cavern-interior element block)")
    _check_materials(materials, attenuation)
    directory = _directory(directory)
    return build_exodus_mesh(exodus_file=Path(exodus_file), salvus_file=directory / "mesh.h5",
                             properties_file=directory / "mesh_properties.json", lower=lower, upper=upper,
                             material=materials[0], attenuation=attenuation, fill_block=fill_block, fill=fill,
                             side_set=side_set, side_set_ids=side_set_ids or {}, expected=expected or {},
                             tolerance=float(tolerance))


def _check_materials(materials: list[dict], attenuation: dict | None) -> None:
    if not materials:
        raise ValueError("at least one material is needed")
    names = [material["name"] for material in materials]
    if len(set(names)) != len(names):
        raise ValueError("material names must be unique")
    tops = [float(material["top_z"]) for material in materials[1:]]
    if any(top <= below for top, below in zip(tops, tops[1:])):
        raise ValueError("material tops must decrease strictly (layers top to bottom)")
    if attenuation is not None:
        missing = [material["name"] for material in materials
                   if material.get("qp") is None or material.get("qs") is None]
        if missing:
            raise ValueError(f"materials {missing} need qp and qs for attenuation")
        if set(attenuation) != {"frequency", "reference_frequency"}:
            raise ValueError("attenuation needs exactly the keys frequency and reference_frequency")
