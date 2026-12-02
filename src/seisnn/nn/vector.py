"""Vector NN forces at many test-mass positions, with surface terms (cuboid-cavern case).

For each position r0 and every force component i, on the native GLL points of
the rock within ``outer_radius`` (the cavity elements optionally left out):

* dipole (total):  G M sum w rho [xi_i - 3 (xi . r^) r^_i] / R^3
* bulk (compression only): -G M sum w rho (div xi) r^_i / R^2
* surface term of a boundary S (normal n out of the rock):
  G M sum_S dA rho (xi . n) (r - r0)_i / R^3

For a smooth field, dipole = bulk + the surface terms of every boundary of the
integration volume (cavern walls, free surface, and the truncation at
``outer_radius``). Elements and faces within ``near_radius`` of r0 use a
subdivided Gauss rule on the Lagrange interpolant of the nodal field instead
of the GLL rule. All terms are linear in the displacement and are evaluated as
matrix products against the streamed volume output.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from seisnn.constants import GRAVITATIONAL_CONSTANT
from seisnn.io.meta import read_time_axis
from seisnn.io.salvus_mesh import block_element_centroids
from seisnn.io.volume import validate_volume_layout
from seisnn.nn.density import read_density_field
from seisnn.nn.geometry import locate_native_point, native_gll_geometry
from seisnn.nn.gradient import displacement_gradient_from_gll
from seisnn.nn.quadrature import face_geometry, project_to_nodes, refined_face_rule, refined_volume_rule
from seisnn.utils import chunk_slices

_FACES = ((0, 0), (0, -1), (1, 0), (1, -1), (2, 0), (2, -1))  # (tensor axis, index)


@dataclass
class FaceSet:
    """Element faces on one boundary: owning element (in the integration set) and GLL point indices."""

    name: str
    element: np.ndarray  # (F,)
    points: np.ndarray  # (F, n, n) flat GLL point index in the element
    coordinates: np.ndarray  # (F, n, n, 3)
    density: np.ndarray  # (F, n, n)
    centroids: np.ndarray  # (F, 3) owning element centroids

    @property
    def size(self) -> int:
        return int(self.element.size)


def face_point_indices(points_1d: int) -> list[np.ndarray]:
    """Flat GLL point indices (n, n) of the six faces of a tensor element."""
    index = np.arange(points_1d**3).reshape(points_1d, points_1d, points_1d)
    return [np.take(index, position, axis=axis) for axis, position in _FACES]


def find_faces(name: str, coordinates: np.ndarray, density: np.ndarray, selector) -> FaceSet:
    """Faces whose GLL points all satisfy ``selector(face_coordinates (F, n, n, 3)) -> (F,) bool``."""
    points_1d = int(round(coordinates.shape[1] ** (1.0 / 3.0)))
    centroids = coordinates.mean(axis=1)
    elements, indices = [], []
    for face in face_point_indices(points_1d):
        selected = np.flatnonzero(selector(coordinates[:, face]))
        elements.append(selected)
        indices.append(np.broadcast_to(face, (selected.size, *face.shape)))
    element = np.concatenate(elements)
    points = np.concatenate(indices) if element.size else np.empty((0, points_1d, points_1d), dtype=int)
    return FaceSet(
        name=name,
        element=element,
        points=points,
        coordinates=coordinates[element[:, None, None], points],
        density=density[element[:, None, None], points],
        centroids=centroids[element],
    )


def cuboid_wall_selector(lower, upper, centroids_outside: np.ndarray, tolerance: float):
    """Selector of faces on the walls of the box [lower, upper] owned by elements outside it."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    def selector(faces: np.ndarray) -> np.ndarray:
        within = np.all((faces >= lower - tolerance) & (faces <= upper + tolerance), axis=(1, 2, 3))
        on_wall = np.zeros(faces.shape[0], dtype=bool)
        for axis in range(3):
            for bound in (lower[axis], upper[axis]):
                on_wall |= np.all(np.abs(faces[..., axis] - bound) <= tolerance, axis=(1, 2))
        return within & on_wall & centroids_outside

    return selector


def sphere_wall_selector(center, radius: float, tolerance: float):
    """Selector of faces on the wall of a spherical void (all rock lies outside it).

    The GLL points of a first-order face on the wall lie on or just inside the
    sphere (its corners are on it), so no other rock face qualifies.
    """
    center = np.asarray(center, dtype=np.float64)

    def selector(faces: np.ndarray) -> np.ndarray:
        return np.all(np.linalg.norm(faces - center, axis=-1) <= float(radius) + tolerance, axis=(1, 2))

    return selector


def plane_selector(axis: int, value: float, tolerance: float):
    def selector(faces: np.ndarray) -> np.ndarray:
        return np.all(np.abs(faces[..., axis] - value) <= tolerance, axis=(1, 2))

    return selector


def planes_selector(axis: int, values, tolerance: float):
    selectors = [plane_selector(axis, value, tolerance) for value in values]

    def selector(faces: np.ndarray) -> np.ndarray:
        return np.logical_or.reduce([select(faces) for select in selectors])

    return selector


def volume_operators(
    *, coordinates, weights, density, location, mass, outer_radius, near_radius, subdivisions
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Dipole ``K`` (3, E, 3, P) and bulk ``B`` (3, E, P) operators of one position, plus diagnostics.

    dipole_i = sum K[i, e, j, p] xi[e, j, p]; bulk_i = sum B[i, e, p] div[e, p].
    """
    prefactor = GRAVITATIONAL_CONSTANT * float(mass)
    offset = coordinates - location
    radius = np.linalg.norm(offset, axis=-1)
    if float(radius.min()) <= 1.0e-6:
        raise ValueError(f"Test mass at {location.tolist()} coincides with a GLL point")
    mask = radius <= outer_radius
    unit = offset / radius[..., None]
    scale = prefactor * weights * density * mask
    identity = np.eye(3)
    dipole = (scale / radius**3)[:, :, None, None] * (identity - 3.0 * unit[..., :, None] * unit[..., None, :])
    bulk = -(scale / radius**2)[..., None] * unit
    near = np.flatnonzero(radius.min(axis=1) <= near_radius)
    diagnostics = {
        "selected": int(mask.sum()),
        "nearest_radius": float(radius.min()),
        "near_elements": int(near.size),
    }
    if near.size:
        if not np.all(mask[near]):
            raise ValueError("near_radius must be smaller than outer_radius")
        n = int(round(coordinates.shape[1] ** (1.0 / 3.0)))
        tensor = coordinates[near].reshape(near.size, n, n, n, 3)
        points, point_weights, basis = refined_volume_rule(tensor, subdivisions)
        point_density = np.einsum(
            "ia,jb,kc,eabc->eijk", basis, basis, basis, density[near].reshape(near.size, n, n, n), optimize=True
        )
        refined_offset = points - location
        refined_radius = np.linalg.norm(refined_offset, axis=-1)
        refined_unit = refined_offset / refined_radius[..., None]
        refined_scale = prefactor * point_weights * point_density
        refined_dipole = (refined_scale / refined_radius**3)[..., None, None] * (
            identity - 3.0 * refined_unit[..., :, None] * refined_unit[..., None, :]
        )
        refined_bulk = -(refined_scale / refined_radius**2)[..., None] * refined_unit
        nodal_dipole = project_to_nodes(refined_dipole, basis).reshape(near.size, n**3, 3, 3)
        nodal_bulk = project_to_nodes(refined_bulk, basis).reshape(near.size, n**3, 3)
        # Static response to a uniform unit displacement: GLL rule vs refined rule.
        gll_static = dipole[near].sum(axis=(0, 1))
        refined_static = nodal_dipole.sum(axis=(0, 1))
        diagnostics["near_gll_vs_refined"] = float(
            np.max(np.abs(gll_static - refined_static)) / np.max(np.abs(refined_static))
        )
        dipole[near] = nodal_dipole
        bulk[near] = nodal_bulk
    return (
        np.ascontiguousarray(dipole.transpose(2, 0, 3, 1)),
        np.ascontiguousarray(bulk.transpose(2, 0, 1)),
        diagnostics,
    )


def surface_operator(faces: FaceSet, *, location, mass, outer_radius, near_radius, subdivisions) -> np.ndarray:
    """Surface operator ``A`` (3, F, n, n, 3): term_i = sum A[i, f, a, b, j] xi_j at the face nodes."""
    prefactor = GRAVITATIONAL_CONSTANT * float(mass)
    if faces.size == 0:
        return np.zeros((3, 0) + faces.points.shape[1:] + (3,))
    area, normal = face_geometry(faces.coordinates, faces.centroids)
    offset = faces.coordinates - location
    radius = np.linalg.norm(offset, axis=-1)
    mask = radius <= outer_radius
    operator = (prefactor * area * faces.density * mask / radius**3)[..., None, None] * (
        offset[..., :, None] * normal[..., None, :]
    )
    near = np.flatnonzero(radius.min(axis=(1, 2)) <= near_radius)
    if near.size:
        points, point_area, point_normal, basis = refined_face_rule(
            faces.coordinates[near], faces.centroids[near], subdivisions
        )
        point_density = np.einsum("ia,jb,fab->fij", basis, basis, faces.density[near])
        refined_offset = points - location
        refined_radius = np.linalg.norm(refined_offset, axis=-1)
        refined = (prefactor * point_area * point_density / refined_radius**3)[..., None, None] * (
            refined_offset[..., :, None] * point_normal[..., None, :]
        )
        operator[near] = np.einsum("fij...,ia,jb->fab...", refined, basis, basis)
    return np.ascontiguousarray(operator.transpose(3, 0, 1, 2, 4))


@dataclass
class VectorRun:
    """Result of :func:`run_vector_nn`; arrays are (positions, 3, times), None after ``check_only``."""

    times: np.ndarray
    positions: np.ndarray
    dipole: np.ndarray | None
    bulk: np.ndarray | None
    surface: dict[str, np.ndarray] = field(default_factory=dict)
    local_displacement: np.ndarray | None = None
    diagnostics: list[dict] = field(default_factory=list)
    n_elements: int = 0
    n_output_elements: int = 0
    excluded_elements: int = 0
    faces: dict[str, int] = field(default_factory=dict)


def block_mask(centroids: np.ndarray, mesh_file: Path, block: int) -> np.ndarray:
    """Elements (by centroid) that belong to Exodus element block ``block`` of ``mesh_file``.

    The two runs of a mesh-cavity pair share every element, so the centroids of
    the cavity-fill block identify the same elements in the volume output.
    """
    from scipy.spatial import cKDTree

    fill = block_element_centroids(mesh_file, block)
    if fill.size == 0:
        raise ValueError(f"{mesh_file} has no elements in element block {block}")
    distance, _ = cKDTree(fill).query(centroids, distance_upper_bound=1.0e-3)
    return np.isfinite(distance)


def _batches(count: int, per_position_bytes: float, memory_gb: float) -> list[slice]:
    size = max(1, int(memory_gb * 1.0e9 // max(per_position_bytes, 1.0)))
    return list(chunk_slices(count, size))


def vector_forces(
    vol,
    *,
    positions: np.ndarray,
    mass: float,
    outer_radius: float,
    near_radius: float,
    subdivisions: int,
    exclude_box: tuple[np.ndarray, np.ndarray] | None = None,
    exclude_block: int | None = None,
    cavity_box: tuple[np.ndarray, np.ndarray] | None = None,
    cavity_sphere: tuple[np.ndarray, float] | None = None,
    surface_terms: tuple[str, ...] = (),
    free_surface_z: float | None = None,
    interfaces_z: tuple[float, ...] = (),
    local_displacement: bool = False,
    time_chunk_size: int = 8,
    memory_gb: float = 4.0,
    check_only: bool = False,
    cache_dir: Path | None = None,
) -> VectorRun:
    """Vector NN forces (dipole, bulk, surface terms) at ``positions`` (m, 3); see the module docstring.

    ``exclude_box``: elements whose centroid lies in this box are left out of
    the integral (the crust-filled cavity). ``exclude_block``: the same for the
    elements of this Exodus element block of the volume's mesh file (the
    crust-filled cavity of an imported mesh). ``cavity_box`` or ``cavity_sphere``
    (centre, radius): the cavern walls for the ``cavern`` surface term.
    ``interfaces_z``: the horizontal material interfaces of the ``interfaces``
    term; it takes the faces of both sides, so it is the density jump times
    xi . n. ``local_displacement`` interpolates the
    displacement at each position (it must lie in an output element).
    """
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    displacement, all_coordinates = vol.displacement, vol.coordinates
    n_output = int(all_coordinates.shape[0])
    points_per_element = int(all_coordinates.shape[1])
    centroids = all_coordinates.mean(axis=1)
    reach = np.min(
        np.stack([np.min(np.linalg.norm(all_coordinates - p, axis=-1), axis=1) for p in positions]), axis=0
    )
    keep = reach <= outer_radius
    excluded = np.zeros(n_output, dtype=bool)
    if exclude_box is not None:
        excluded = np.all((centroids > exclude_box[0]) & (centroids < exclude_box[1]), axis=1)
    if exclude_block is not None:
        if vol.mesh_file is None:
            raise ValueError("exclude_block needs a volume opened with its Salvus mesh file")
        excluded |= block_mask(centroids, vol.mesh_file, exclude_block)
    keep &= ~excluded
    keep = np.flatnonzero(keep)
    coordinates = all_coordinates[keep]
    lower, upper = coordinates.min(axis=1), coordinates.max(axis=1)
    for position in positions:
        if np.any(np.all((position >= lower) & (position <= upper), axis=1)):
            raise ValueError(f"Test mass at {position.tolist()} lies inside an integrated element, not in the void")
    weights, _, derivative, inverse_jacobian = vol.geometry(keep)
    density = vol.density(keep)
    local = None
    if local_displacement:
        local = [locate_native_point(all_coordinates, position)[:2] for position in positions]
    scale = float(np.max(np.ptp(coordinates, axis=(0, 1))))
    tolerance = max(1.0e-6, 1.0e-9 * scale)
    face_sets = []
    if "cavern" in surface_terms:
        if (cavity_box is None) == (cavity_sphere is None):
            raise ValueError("the cavern surface term needs one of cavity_box and cavity_sphere")
        if cavity_box is not None:
            outside = ~np.all((coordinates.mean(axis=1) > cavity_box[0])
                              & (coordinates.mean(axis=1) < cavity_box[1]), axis=1)
            selector = cuboid_wall_selector(*cavity_box, outside, tolerance)
        else:
            selector = sphere_wall_selector(cavity_sphere[0], cavity_sphere[1], tolerance)
        face_sets.append(find_faces("cavern", coordinates, density, selector))
    if "z1" in surface_terms:
        if free_surface_z is None:
            raise ValueError("the z1 surface term needs free_surface_z")
        face_sets.append(find_faces("z1", coordinates, density, plane_selector(2, free_surface_z, tolerance)))
    if "interfaces" in surface_terms:
        if not interfaces_z:
            raise ValueError("the interfaces surface term needs interfaces_z")
        face_sets.append(find_faces("interfaces", coordinates, density,
                                    planes_selector(2, interfaces_z, tolerance)))
    times = vol.times
    run = VectorRun(
        times=times, positions=positions, dipole=None, bulk=None,
        n_elements=int(keep.size), n_output_elements=n_output, excluded_elements=int(excluded.sum()),
        faces={faces.name: faces.size for faces in face_sets},
    )
    options = dict(mass=mass, outer_radius=outer_radius, near_radius=near_radius, subdivisions=subdivisions)
    if check_only:
        for position in positions:
            _, _, diagnostics = volume_operators(coordinates=coordinates, weights=weights, density=density,
                                                 location=position, **options)
            run.diagnostics.append(diagnostics)
        return run

    n_times = int(displacement.shape[0])
    m = positions.shape[0]
    dipole_out = np.empty((m, 3, n_times))
    bulk_out = np.empty_like(dipole_out)
    surface_out = {faces.name: np.empty_like(dipole_out) for faces in face_sets}
    local_out = np.empty_like(dipole_out) if local is not None else None
    per_position = 8.0 * 12.0 * coordinates.shape[0] * points_per_element
    batches = _batches(m, per_position, memory_gb)
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix="seisnn-div-") as scratch:
        divergence_cache = None
        if len(batches) > 1:
            divergence_cache = np.lib.format.open_memmap(
                Path(scratch) / "divergence.npy", mode="w+", dtype=np.float32,
                shape=(n_times, coordinates.shape[0], points_per_element),
            )
        for batch_number, batch in enumerate(batches):
            # Fill preallocated matrices position by position (no second copy of the batch).
            batch_positions = positions[batch]
            n_points = coordinates.shape[0] * points_per_element
            dipole_matrix = np.empty((3 * len(batch_positions), 3 * n_points))
            bulk_matrix = np.empty((3 * len(batch_positions), n_points))
            for row, position in enumerate(batch_positions):
                dipole, bulk, diagnostics = volume_operators(
                    coordinates=coordinates, weights=weights, density=density, location=position, **options
                )
                dipole_matrix[3 * row:3 * row + 3] = dipole.reshape(3, -1)
                bulk_matrix[3 * row:3 * row + 3] = bulk.reshape(3, -1)
                run.diagnostics.append(diagnostics)
                del dipole, bulk
            surface_matrices = {
                faces.name: np.stack([surface_operator(faces, location=position, **options)
                                      for position in positions[batch]])
                for faces in face_sets
            }
            for time_slice in chunk_slices(n_times, time_chunk_size):
                xi = np.asarray(displacement[time_slice, :, :, :points_per_element])[:, keep].astype(np.float64)
                if not np.all(np.isfinite(xi)):
                    raise ValueError(f"Non-finite displacement in time slice {time_slice}")
                if divergence_cache is not None and batch_number > 0:
                    divergence = np.asarray(divergence_cache[time_slice], dtype=np.float64)
                else:
                    gradient = displacement_gradient_from_gll(
                        displacement=xi, derivative=derivative, inverse_jacobian=inverse_jacobian
                    )
                    divergence = gradient[:, :, 0, :] + gradient[:, :, 4, :] + gradient[:, :, 8, :]
                    del gradient
                    if divergence_cache is not None:
                        divergence_cache[time_slice] = divergence
                t = xi.shape[0]
                dipole_out[batch, :, time_slice] = (
                    (xi.reshape(t, -1) @ dipole_matrix.T).reshape(t, -1, 3).transpose(1, 2, 0)
                )
                bulk_out[batch, :, time_slice] = (
                    (divergence.reshape(t, -1) @ bulk_matrix.T).reshape(t, -1, 3).transpose(1, 2, 0)
                )
                for faces in face_sets:
                    nodal = xi[:, faces.element[:, None, None], :, faces.points]  # (F, n, n, t, 3)
                    surface_out[faces.name][batch, :, time_slice] = np.einsum(
                        "fuvtj,pifuvj->pit", nodal, surface_matrices[faces.name], optimize=True
                    )
                if local_out is not None and batch_number == 0:
                    full = np.asarray(displacement[time_slice, :, :, :points_per_element], dtype=np.float64)
                    for index, (element, element_weights) in enumerate(local):
                        local_out[index, :, time_slice] = np.einsum("tcp,p->ct", full[:, element], element_weights)
                print(f"Batch {batch_number + 1}/{len(batches)}: time samples "
                      f"{time_slice.start + 1}-{time_slice.stop}/{n_times}", flush=True)
        del divergence_cache
    for name, array in [("dipole", dipole_out), ("bulk", bulk_out), *surface_out.items()]:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Calculated {name} forces are not finite")
    run.dipole, run.bulk, run.surface, run.local_displacement = dipole_out, bulk_out, surface_out, local_out
    return run


def trilinear_gll_coordinates(corners: np.ndarray, order: int = 4) -> np.ndarray:
    """GLL coordinates (E, (order+1)^3, 3) of tensor-ordered Hex8 elements (corners (E, 8, 3))."""
    from seisnn.nn.gll import gll_nodes_weights_derivative

    nodes = gll_nodes_weights_derivative(order + 1)[0]
    reference = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    signs = np.array([[i, j, k] for k in (-1.0, 1.0) for j in (-1.0, 1.0) for i in (-1.0, 1.0)])
    shape = np.prod(1.0 + reference[:, None, :] * signs[None], axis=2) / 8.0  # (P, 8)
    return np.einsum("pc,ecd->epd", shape, corners)


def element_static_dipole(coordinates: np.ndarray, location: np.ndarray, subdivisions: int | None,
                          chunk: int = 16) -> np.ndarray:
    """Static dipole response (E, 3, 3) of each element to a uniform unit displacement (unit density).

    ``subdivisions=None`` uses the GLL rule on the element's own points; otherwise
    the subdivided Gauss rule.
    """
    identity = np.eye(3)

    def response(points, weights):
        offset = points - location
        radius = np.linalg.norm(offset, axis=-1)
        unit = offset / radius[..., None]
        kernel = (weights / radius**3)[..., None, None] * (identity - 3.0 * unit[..., :, None] * unit[..., None, :])
        return kernel.reshape(points.shape[0], -1, 3, 3).sum(axis=1)

    if subdivisions is None:
        return response(coordinates, native_gll_geometry(coordinates)[0])
    n = int(round(coordinates.shape[1] ** (1.0 / 3.0)))
    result = []
    for start in range(0, coordinates.shape[0], chunk):
        tensor = coordinates[start:start + chunk].reshape(-1, n, n, n, 3)
        points, weights, _ = refined_volume_rule(tensor, subdivisions)
        result.append(response(points, weights))
    return np.concatenate(result) if result else np.zeros((0, 3, 3))


def near_field_report(
    *, mesh_file: Path, positions: np.ndarray, near_radius: float, subdivisions: int,
    exclude_box: tuple[np.ndarray, np.ndarray] | None = None, exclude_block: int | None = None, order: int = 4,
) -> list[dict]:
    """Mesh-only near-field check per position (no wavefield needed).

    The static dipole response to a uniform displacement of every rock element
    within ``near_radius`` is computed with the order-``order`` GLL rule, the
    refined rule at ``subdivisions`` and at twice as many. Errors are
    element-wise absolute sums relative to the finest rule (as in the gated
    gate, to avoid cancellation): ``gll_error`` is what the refinement fixes,
    ``refined_error`` what remains. If no rock lies within ``near_radius`` (a
    large cavity), the elements within ``near_radius`` of the nearest rock are
    checked instead: their ``gll_error`` is then the error of the GLL rule the
    NN actually uses there (``window_m`` gives the radius checked). Raises if a
    position lies in a rock element.
    """
    with h5py.File(mesh_file, "r") as mesh:
        corners = np.asarray(mesh["MODEL/coordinates"], dtype=np.float64)
    centroids = corners.mean(axis=1)
    lower, upper = corners.min(axis=1), corners.max(axis=1)
    diagonal = np.max(np.linalg.norm(corners - centroids[:, None], axis=-1), axis=1)
    keep = np.ones(corners.shape[0], dtype=bool)
    if exclude_box is not None:
        keep = ~np.all((centroids > exclude_box[0]) & (centroids < exclude_box[1]), axis=1)
    if exclude_block is not None:
        keep &= ~block_mask(centroids, mesh_file, exclude_block)
    reports = []
    for position in np.atleast_2d(positions):
        if np.any(keep & np.all((position >= lower) & (position <= upper), axis=1)):
            raise ValueError(f"Test mass at {position.tolist()} lies inside a rock element")
        reach = np.linalg.norm(centroids - position, axis=1) - diagonal
        window = max(near_radius, float(np.min(np.linalg.norm(corners[keep] - position, axis=-1))) + near_radius)
        candidates = np.flatnonzero(keep & (reach <= window))
        coordinates = trilinear_gll_coordinates(corners[candidates], order)
        distance = np.linalg.norm(coordinates - position, axis=-1).min(axis=1)
        nearest = float(distance.min())
        window = near_radius if nearest <= near_radius else nearest + near_radius
        coordinates = coordinates[distance <= window]
        static = {name: element_static_dipole(coordinates, position, levels)
                  for name, levels in (("gll", None), ("refined", subdivisions), ("finest", 2 * subdivisions))}
        scale = np.sum(np.abs(static["finest"]), axis=0)
        error = {name: float(np.max(np.sum(np.abs(static[name] - static["finest"]), axis=0) / scale))
                 for name in ("gll", "refined")}
        reports.append({
            "location_m": position.tolist(),
            "nearest_rock_point_m": nearest,
            "window_m": window,
            "near_elements": int(coordinates.shape[0]),
            "gll_error": error["gll"],
            "refined_error": error["refined"],
        })
    return reports
