"""All-hex Gmsh mesh of a layered box with an optional spherical cavity.

Horizontal layers are boxes fragmented into one conforming model; the sphere is
cut out of the layer that contains it. A tetrahedral precursor is sized by
background fields (in precursor sizes, twice the final hex size):

* each layer: its own wavelength size, restricted to its volumes;
* below each interface: growth from the layer above to the layer's own size over
  ``interface_transition_elements`` final elements;
* around the cavity: ``precursor_size_factor * boundary_size`` at the wall,
  growing by ``growth_ratio`` per element to the layer size.

``Mesh.SubdivisionAlgorithm = 2`` then splits every tetrahedron into four
first-order hexahedra. Physical groups: one volume per material, the six box
faces ``x0 x1 y0 y1 z0 z1`` (IDs 101-106) and the cavity wall ``cavern`` (107).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seisnn.mesh.gmsh_box import FACE_IDS, classify_surface
from seisnn.mesh.quality import write_gmsh_mesh_properties

CAVERN_ID = 107


@dataclass(frozen=True)
class Layer:
    name: str
    top_z: float  # layer top [m]
    size: float  # final hex size [m]


@dataclass(frozen=True)
class Sphere:
    center: tuple[float, float, float]
    radius: float
    boundary_size: float  # final hex size at the wall [m]
    precursor_size_factor: float = 2.0


def _volumes_between(gmsh, top: float, bottom: float) -> list[int]:
    return [tag for _, tag in gmsh.model.getEntities(3)
            if bottom < gmsh.model.occ.getCenterOfMass(3, tag)[2] < top]


def build_layered_cavity_mesh(
    *,
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
    layers: list[Layer],
    sphere: Sphere | None,
    growth_ratio: float | None,
    interface_transition_elements: float | None,
    algorithm_3d: int,
    mesh_file: Path,
    properties_file: Path,
) -> dict:
    """Write the all-hex Gmsh mesh and its quality report; return counts and sizes."""
    import gmsh

    if not layers or layers[0].top_z != float(upper[2]):
        raise ValueError("the first layer must start at the domain top")
    tops = [layer.top_z for layer in layers] + [float(lower[2])]
    if any(not upper_z > lower_z for upper_z, lower_z in zip(tops, tops[1:])):
        raise ValueError("layer tops must decrease strictly and lie inside the domain")
    if len(layers) > 1 and not (interface_transition_elements and interface_transition_elements > 0):
        raise ValueError("a layered mesh needs interface_transition_elements > 0")
    host = None
    if sphere is not None:
        cz, radius = float(sphere.center[2]), float(sphere.radius)
        host = next((i for i in range(len(layers)) if tops[i] > cz + radius and cz - radius > tops[i + 1]), None)
        if host is None:
            raise ValueError("the sphere must lie inside one layer")
        if not (growth_ratio and growth_ratio > 1.0):
            raise ValueError("a cavity mesh needs growth_ratio > 1")
        if not 0.0 < sphere.precursor_size_factor <= 2.0:
            raise ValueError("precursor_size_factor must be in (0, 2]")
    precursor = [2.0 * layer.size for layer in layers]
    near = None if sphere is None else float(sphere.precursor_size_factor) * float(sphere.boundary_size)
    mesh_file.parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm_3d)
        # The background fields below give every size; keep fine boundary meshes local.
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", min(precursor + ([near] if near else [])))
        gmsh.option.setNumber("Mesh.MeshSizeMax", max(precursor))
        gmsh.model.add("layered_cavity_3d")
        dx, dy = upper[0] - lower[0], upper[1] - lower[1]
        boxes = [gmsh.model.occ.addBox(lower[0], lower[1], tops[i + 1], dx, dy, tops[i] - tops[i + 1])
                 for i in range(len(layers))]
        if len(boxes) > 1:
            # A conforming interface between the layers before the cavity is cut.
            gmsh.model.occ.fragment([(3, boxes[0])], [(3, tag) for tag in boxes[1:]])
        gmsh.model.occ.synchronize()
        if sphere is not None:
            host_volumes = _volumes_between(gmsh, tops[host], tops[host + 1])
            ball = gmsh.model.occ.addSphere(*map(float, sphere.center), float(sphere.radius))
            gmsh.model.occ.cut([(3, tag) for tag in host_volumes], [(3, ball)])
            gmsh.model.occ.synchronize()
        layer_volumes = [_volumes_between(gmsh, tops[i], tops[i + 1]) for i in range(len(layers))]
        if any(len(volumes) != 1 for volumes in layer_volumes):
            raise ValueError(f"expected one volume per layer, found {layer_volumes}")
        for index, (layer, volumes) in enumerate(zip(layers, layer_volumes), start=1):
            gmsh.model.addPhysicalGroup(3, volumes, index, layer.name)

        boundaries = [{tag for dim, tag in gmsh.model.getBoundary([(3, t) for t in volumes], oriented=False)
                       if dim == 2} for volumes in layer_volumes]
        interfaces = [sorted(boundaries[i] & boundaries[i + 1]) for i in range(len(layers) - 1)]
        if any(not surfaces for surfaces in interfaces):
            raise ValueError("could not identify every layer interface")
        groups: dict[str, list[int]] = {}
        shared = set().union(*map(set, interfaces)) if interfaces else set()
        for tag in sorted(set().union(*boundaries) - shared):
            try:
                name = classify_surface(gmsh, tag, lower, upper)
            except ValueError:
                if sphere is None:
                    raise
                name = "cavern"
            groups.setdefault(name, []).append(tag)
        for name, tags in groups.items():
            gmsh.model.addPhysicalGroup(2, tags, CAVERN_ID if name == "cavern" else FACE_IDS[name], name)
        if sphere is not None and not groups.get("cavern"):
            raise ValueError("could not identify the cavity wall")

        field = gmsh.model.mesh.field
        sizes = []
        for index, volumes in enumerate(layer_volumes):
            constant = field.add("MathEval")
            field.setString(constant, "F", repr(precursor[index]))
            sizes.append(_restrict(field, constant, volumes))
            if index > 0 and precursor[index - 1] < precursor[index]:
                width = float(interface_transition_elements) * layers[index].size
                sizes.append(_restrict(field, _threshold(field, interfaces[index - 1], precursor[index - 1],
                                                         precursor[index], width), volumes))
        if sphere is not None:
            width = max(0.0, (layers[host].size - float(sphere.boundary_size)) / (float(growth_ratio) - 1.0))
            sizes.append(_restrict(field, _threshold(field, groups["cavern"], near, precursor[host], width),
                                   layer_volumes[host]))
        combined = field.add("Min")
        field.setNumbers(combined, "FieldsList", sizes)
        field.setAsBackgroundMesh(combined)

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")
        precursor_types, precursor_tags, _ = gmsh.model.mesh.getElements(3)
        names = [gmsh.model.mesh.getElementProperties(kind)[0] for kind in precursor_types]
        if not names or any("Tetrahedron 4" not in name for name in names):
            raise ValueError(f"Expected an all-tetrahedral precursor mesh; found {names}")
        precursor_count = sum(len(tags) for tags in precursor_tags)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
        gmsh.model.mesh.refine()
        element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
        names = [gmsh.model.mesh.getElementProperties(kind)[0] for kind in element_types]
        if not names or any("Hexahedron 8" not in name for name in names):
            raise ValueError(f"Gmsh tetra-to-hex subdivision left unsupported 3-D elements: {names}")
        tags = np.concatenate(element_tags)
        determinants = np.asarray(gmsh.model.mesh.getElementQualities(tags.tolist(), "minDetJac"))
        inverted = int(np.count_nonzero(determinants <= 0.0))
        if inverted or not np.all(np.isfinite(determinants)):
            raise ValueError(f"Invalid all-hex mesh after subdivision: {inverted} elements with minDetJac <= 0")
        gmsh.write(str(mesh_file))
        report = write_gmsh_mesh_properties(gmsh=gmsh, mesh_file=mesh_file, properties_file=properties_file)
    finally:
        gmsh.finalize()
    return {
        "precursor_tetrahedra": int(precursor_count),
        "hexahedra": int(tags.size),
        "layer_sizes_m": {layer.name: float(layer.size) for layer in layers},
        "cavity_wall_size_m": None if sphere is None else float(sphere.boundary_size),
        "min_det_jacobian": float(determinants.min()),
        "quality_warnings": len(report["validation"]["warnings"]),
    }


def _restrict(field, source: int, volumes: list[int]) -> int:
    restrict = field.add("Restrict")
    field.setNumber(restrict, "InField", source)
    field.setNumbers(restrict, "VolumesList", volumes)
    return restrict


def _threshold(field, surfaces: list[int], size_min: float, size_max: float, width: float) -> int:
    distance = field.add("Distance")
    field.setNumbers(distance, "SurfacesList", surfaces)
    field.setNumber(distance, "Sampling", 200)
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", distance)
    field.setNumber(threshold, "SizeMin", size_min)
    field.setNumber(threshold, "SizeMax", size_max)
    field.setNumber(threshold, "DistMin", 0.0)
    field.setNumber(threshold, "DistMax", width)
    return threshold
