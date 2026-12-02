"""Newtonian-noise forces on the native GLL points of a :class:`seisnn.Volume`.

* :func:`nn_forces`: the force along each test-mass direction, with the near-field
  treatment :class:`~seisnn.Affine`, :class:`~seisnn.Shell` or :class:`~seisnn.Gated`.
* :func:`nn_force_vectors`: all three force components at each position, with the
  surface terms of the cavity wall, the free surface and material interfaces.
* :func:`nn_check`, :func:`near_field_check`: checks that read no wavefield.
* :func:`roi_mask`: the volume-output region of a simulation, checked against the NN spheres.

``dipole`` is the total NN inside the integration sphere; ``bulk`` is the
compression-only term. Forces are for the source of the simulation (1 N).
"""

from __future__ import annotations

import numpy as np

from seisnn.io.results import Forces
from seisnn.nn.forces import calculate_forces
from seisnn.nn.kernels import integration_kernels
from seisnn.nn.nearfield.affine import dipole_regularization_radii
from seisnn.nn.nearfield.gated import near_field_check as _gate
from seisnn.options import Affine, Cuboid, Gated, Shell, Sphere
from seisnn.utils import jsonable
from seisnn.volume import Volume

#: Kernel entries that are scalars (kept as diagnostics).
_DIAGNOSTIC_KEYS = (
    "selected", "nearest_radius", "integrated_volume", "regularization_radius",
    "local_element", "local_residual", "local_density",
)


class GateFailed(RuntimeError):
    """The mesh-only near-field gate of :class:`~seisnn.Gated` failed; no wavefield was read."""

    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


def _unit(directions) -> np.ndarray:
    directions = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        raise ValueError("test-mass directions must be non-zero")
    if np.all(np.abs(norms - 1.0) <= 1e-12):
        return directions  # already unit vectors: keep them bit for bit
    return directions / norms[:, None]


def _scalar_setup(vol: Volume, positions, directions, mass, outer_radius, near_field):
    """Gate, element selection, geometry, density and kernels (shared by nn_forces and nn_check)."""
    if not isinstance(near_field, (Affine, Shell, Gated)):
        raise TypeError("near_field must be seisnn.Affine, seisnn.Shell or seisnn.Gated")
    locations = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    directions = _unit(directions)
    if directions.shape != locations.shape:
        raise ValueError("positions and directions must have the same shape (n, 3)")
    outer_radius = float(outer_radius)
    inner_radius = None if isinstance(near_field, Gated) else float(near_field.inner_radius)
    gate = None
    element_indices = None
    if isinstance(near_field, Gated):
        if vol.mesh_file is None:
            raise ValueError("the gated near-field check needs a volume opened with its mesh file")
        # Mesh-only; runs before any wavefield is read. The errors are relative, so the
        # (constant) density of the test integrals does not matter.
        gate = _gate(mesh_file=vol.mesh_file, locations=locations, directions=directions, density=1.0,
                     radius_limit=float(near_field.radius), subdivisions=int(near_field.subdivisions),
                     tolerance=float(near_field.tolerance))
        if not gate["passed"]:
            raise GateFailed("Near-field gate failed: test mass not in the void, or GLL quadrature "
                             f"error above {gate['tolerance']:g}", gate)
        if near_field.restrict_to_sphere:
            # Output elements with at least one GLL point inside an integration sphere.
            reach = np.min(np.stack([np.min(np.linalg.norm(vol.coordinates - location, axis=-1), axis=1)
                                     for location in locations]), axis=0)
            element_indices = np.flatnonzero(reach <= outer_radius)
    coordinates = vol.element_coordinates(element_indices)
    weights, shape_order, derivative, inverse_jacobian = vol.geometry(element_indices)
    density = vol.density(element_indices)
    regularization_radii = maximum_radii = None
    if isinstance(near_field, Affine):
        regularization_radii, maximum_radii = dipole_regularization_radii(
            coordinates=coordinates, locations=locations, inner_radius=inner_radius, outer_radius=outer_radius,
            domain_bounds=near_field.domain_bounds, roi=near_field.roi,
            requested=near_field.regularization_radius, safety_factor=near_field.safety_factor)
    kernels = integration_kernels(
        coordinates=coordinates, volume_weights=weights, density=density, mass=float(mass), locations=locations,
        directions=directions, outer_radius=outer_radius, inner_radius=inner_radius,
        regularization_radii=regularization_radii)
    diagnostics = [{key: kernel[key] for key in _DIAGNOSTIC_KEYS if key in kernel} for kernel in kernels]
    for entry, maximum in zip(diagnostics, [] if maximum_radii is None else maximum_radii):
        entry["maximum_regularization_radius"] = float(maximum)
    setup = {
        "locations": locations, "directions": directions, "element_indices": element_indices,
        "derivative": derivative, "inverse_jacobian": inverse_jacobian, "density": density, "kernels": kernels,
        "points_per_element": int(coordinates.shape[1]),
    }
    summary = {
        "strategy": near_field.kind, "outer_radius": outer_radius, "inner_radius": inner_radius,
        "n_elements": int(coordinates.shape[0]), "n_output_elements": vol.n_elements,
        "points_per_element": int(coordinates.shape[1]), "shape_order": int(shape_order),
        "density_range": (float(density.min()), float(density.max())),
        "diagnostics": diagnostics, "near_field_gate": gate,
    }
    return setup, summary


def nn_forces(vol: Volume, *, positions, directions, mass: float, outer_radius: float, near_field,
              names=None, time_chunk_size: int = 8) -> Forces:
    """NN force [N] along each test-mass direction, for every time of ``vol``.

    ``positions`` (n, 3) [m] and ``directions`` (n, 3) of the test masses, all of
    ``mass`` [kg]; material within ``outer_radius`` [m] is integrated, with the
    near-field treatment ``near_field``. ``Forces.extra["local_displacement"]``
    holds the displacement at each test mass along its direction (Affine only).
    """
    if int(time_chunk_size) <= 0:
        raise ValueError("time_chunk_size must be positive")
    setup, summary = _scalar_setup(vol, positions, directions, mass, outer_radius, near_field)
    bulk, dipole, local_displacement = calculate_forces(
        displacement_dataset=vol.displacement, points_per_element=setup["points_per_element"],
        derivative=setup["derivative"], inverse_jacobian=setup["inverse_jacobian"], density=setup["density"],
        kernels=setup["kernels"], directions=setup["directions"], time_chunk_size=int(time_chunk_size),
        element_indices=setup["element_indices"])
    count = setup["locations"].shape[0]
    names = list(names) if names is not None else [f"TM{index}" for index in range(count)]
    extra = {} if local_displacement is None else {"local_displacement": local_displacement}
    attrs = _attrs(vol, summary, near_field)
    return Forces(time=vol.times, dipole=dipole, bulk=bulk, names=names, positions=setup["locations"],
                  orientations=setup["directions"], mass_kg=float(mass), extra=extra, attrs=attrs)


def _attrs(vol: Volume, summary: dict, near_field) -> dict:
    attrs = {key: value for key, value in summary.items() if key not in ("diagnostics", "near_field_gate")}
    attrs["near_field"] = {"kind": near_field.kind, **{key: value for key, value in vars(near_field).items()}}
    attrs["diagnostics"] = summary["diagnostics"]
    if summary.get("near_field_gate") is not None:
        attrs["near_field_gate"] = summary["near_field_gate"]
    attrs["inputs"] = {name: str(path) for name, path in vol.files.items()}
    return jsonable(attrs)


def _vector_options(*, positions, mass, outer_radius, near_field, cavity, exclude_cavity, surface_terms,
                    free_surface_z, interfaces_z, exclude_block=None) -> dict:
    if not isinstance(near_field, Gated):
        raise TypeError("nn_force_vectors integrates all material: near_field must be seisnn.Gated")
    surface_terms = tuple(surface_terms)
    unknown = set(surface_terms) - {"cavern", "z1", "interfaces"}
    if unknown:
        raise ValueError(f"unknown surface terms {sorted(unknown)}; expected cavern, z1, interfaces")
    if cavity is not None and not isinstance(cavity, (Cuboid, Sphere)):
        raise TypeError("cavity must be seisnn.Cuboid or seisnn.Sphere")
    if exclude_cavity and not isinstance(cavity, Cuboid):
        raise ValueError("exclude_cavity needs a Cuboid cavity")
    box = (cavity.lower, cavity.upper) if isinstance(cavity, Cuboid) else None
    sphere = ((np.asarray(cavity.center, dtype=np.float64), float(cavity.radius))
              if isinstance(cavity, Sphere) else None)
    return dict(
        positions=np.atleast_2d(np.asarray(positions, dtype=np.float64)), mass=float(mass),
        outer_radius=float(outer_radius), near_radius=float(near_field.radius),
        subdivisions=int(near_field.subdivisions), exclude_box=box if exclude_cavity else None,
        exclude_block=None if exclude_block is None else int(exclude_block),
        cavity_box=box, cavity_sphere=sphere, surface_terms=surface_terms,
        free_surface_z=None if free_surface_z is None else float(free_surface_z),
        interfaces_z=tuple(float(z) for z in interfaces_z),
    )


def nn_force_vectors(vol: Volume, *, positions, mass: float, outer_radius: float, near_field: Gated,
                     cavity=None, exclude_cavity: bool = False, exclude_block: int | None = None, surface_terms=(),
                     free_surface_z=None, interfaces_z=(), local_displacement: bool = False, names=None,
                     time_chunk_size: int = 8, memory_gb: float = 4.0, cache_dir=None) -> Forces:
    """Three-component NN force [N] at each test-mass position, with surface terms.

    One channel per position and component (``<name>_x``, ``_y``, ``_z``).
    ``cavity`` (:class:`~seisnn.Cuboid` or :class:`~seisnn.Sphere`) gives the walls of
    the ``"cavern"`` surface term; ``exclude_cavity`` leaves the elements inside a
    cuboid out of the integral (a crust-filled cavity); ``exclude_block`` does the same for an
    Exodus element block of an imported mesh (:func:`seisnn.meshing.exodus_mesh`). ``surface_terms``: any of
    ``"cavern"``, ``"z1"`` (the free surface at ``free_surface_z``) and
    ``"interfaces"`` (horizontal interfaces at ``interfaces_z``); each becomes
    ``Forces.extra["surface_<term>"]``. ``local_displacement`` adds the
    displacement at each position (``extra["local_displacement"]``; the position
    must lie in an output element). ``memory_gb`` bounds the operator memory per
    batch of positions.
    """
    from seisnn.nn.vector import vector_forces

    options = _vector_options(positions=positions, mass=mass, outer_radius=outer_radius, near_field=near_field,
                              cavity=cavity, exclude_cavity=exclude_cavity, surface_terms=surface_terms,
                              free_surface_z=free_surface_z, interfaces_z=interfaces_z, exclude_block=exclude_block)
    run = vector_forces(vol, **options, local_displacement=bool(local_displacement),
                        time_chunk_size=int(time_chunk_size), memory_gb=float(memory_gb), cache_dir=cache_dir)
    count = run.positions.shape[0]
    base = list(names) if names is not None else [f"TM{index}" for index in range(count)]
    if len(base) != count:
        raise ValueError(f"{len(base)} names for {count} positions")
    n_times = run.times.size

    def channels(array):
        return np.asarray(array).reshape(-1, n_times)

    extra = {f"surface_{name}": channels(values) for name, values in run.surface.items()}
    if run.local_displacement is not None:
        extra["local_displacement"] = channels(run.local_displacement)
    summary = {"strategy": "gated-vector", "outer_radius": float(outer_radius), "n_elements": run.n_elements,
               "n_output_elements": run.n_output_elements, "excluded_elements": run.excluded_elements,
               "faces": run.faces, "surface_terms": list(options["surface_terms"]),
               "diagnostics": run.diagnostics}
    return Forces(time=run.times, dipole=channels(run.dipole), bulk=channels(run.bulk),
                  names=[f"{name}_{axis}" for name in base for axis in "xyz"],
                  positions=np.repeat(run.positions, 3, axis=0), orientations=np.tile(np.eye(3), (count, 1)),
                  mass_kg=float(mass), extra=extra, attrs=_attrs(vol, summary, near_field))


def nn_check(vol: Volume, *, positions, outer_radius: float, near_field, directions=None, cavity=None,
             exclude_cavity: bool = False, exclude_block: int | None = None, surface_terms=(), free_surface_z=None,
             interfaces_z=()) -> dict:
    """What a force evaluation would integrate, without reading the wavefield.

    With ``directions``: the setup of :func:`nn_forces` (per test mass: GLL points
    selected, nearest point, integrated volume, regularization radius; the gate
    report for Gated). Without: the setup of :func:`nn_force_vectors` (elements,
    excluded elements, faces per surface term, near-field operator diagnostics).
    """
    if directions is not None:
        _, summary = _scalar_setup(vol, positions, directions, 1.0, outer_radius, near_field)
        return jsonable(summary)
    from seisnn.nn.vector import vector_forces

    options = _vector_options(positions=positions, mass=1.0, outer_radius=outer_radius, near_field=near_field,
                              cavity=cavity, exclude_cavity=exclude_cavity, surface_terms=surface_terms,
                              free_surface_z=free_surface_z, interfaces_z=interfaces_z, exclude_block=exclude_block)
    run = vector_forces(vol, **options, check_only=True)
    return jsonable({"strategy": "gated-vector", "n_elements": run.n_elements,
                     "n_output_elements": run.n_output_elements, "excluded_elements": run.excluded_elements,
                     "faces": run.faces, "diagnostics": run.diagnostics})


def near_field_check(mesh_file, *, positions, near_field: Gated, exclude=None,
                     exclude_block: int | None = None) -> list[dict]:
    """Mesh-only check of the quadrature near each position (run it before simulating).

    For every rock element within ``near_field.radius`` [m] of a position, the static
    dipole response computed with the order-4 GLL rule and with the subdivided rule
    is compared with twice the subdivision. Returns per position
    ``nearest_rock_point_m``, ``near_elements``, ``gll_error`` and
    ``refined_error``. ``exclude`` (a crust-filled :class:`~seisnn.Cuboid`) or
    ``exclude_block`` (an Exodus element block): its elements are left out. Raises if
    a position lies inside a rock element.
    """
    from seisnn.nn.vector import near_field_report

    if not isinstance(near_field, Gated):
        raise TypeError("near_field must be seisnn.Gated")
    box = None
    if exclude is not None:
        if not isinstance(exclude, Cuboid):
            raise TypeError("exclude must be a seisnn.Cuboid")
        box = (exclude.lower, exclude.upper)
    return near_field_report(mesh_file=mesh_file, positions=np.atleast_2d(np.asarray(positions, dtype=float)),
                             near_radius=float(near_field.radius), subdivisions=int(near_field.subdivisions),
                             exclude_box=box, exclude_block=None if exclude_block is None else int(exclude_block))


def roi_mask(corners, *, center, radius: float, nn_positions=(), nn_radius: float | None = None) -> np.ndarray:
    """Boolean element mask of the spherical volume-output region (elements whose centroid is within ``radius``).

    ``corners`` (elements, 8, 3) [m], e.g. Salvus' ``mesh.get_element_nodes()``.
    Raises if the region misses any element that reaches into the NN sphere of
    radius ``nn_radius`` around one of ``nn_positions``.
    """
    corners = np.asarray(corners, dtype=float)
    center = np.asarray(center, dtype=float)
    centroids = corners.mean(axis=1)
    mask = np.linalg.norm(centroids - center, axis=1) <= float(radius)
    if not np.any(mask):
        raise ValueError("The spherical region of interest contains no mesh elements")
    if len(nn_positions):
        if nn_radius is None:
            raise ValueError("nn_positions need nn_radius")
        half_diagonal = np.max(np.linalg.norm(corners - centroids[:, None, :], axis=2), axis=1)
        for location in np.atleast_2d(np.asarray(nn_positions, dtype=float)):
            reach = np.linalg.norm(centroids - location, axis=1) - half_diagonal
            needed = reach <= float(nn_radius)
            if not np.all(mask[needed]):
                raise ValueError(
                    f"region of interest misses {int(np.sum(needed & ~mask))} elements of the "
                    f"{float(nn_radius):g} m NN sphere around {location.tolist()}; enlarge its radius")
    return mask
