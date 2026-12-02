"""Vector NN with near-field refinement and surface terms (seisnn.nn.vector), on exact synthetic fields.

A cubic grid of order-4 elements fills the box [-6, 6]^3; the cuboid
x in [-4, 4], y in [-2, 1], z in [-1, 1] is the cavity (its elements are left
out of the integral). For a uniform displacement xi the integral is pure
surface terms: the cavity walls give -(4 pi / 3) G rho M C_cuboid xi and the
outer box +(4 pi / 3) G rho M C_box xi (rigid translation of a filled box).
"""

import numpy as np
import pytest

from helpers import box_elements, run_vector_nn, write_box_files
from seisnn.constants import GRAVITATIONAL_CONSTANT
from seisnn.nn.geometry import native_gll_geometry
from seisnn.nn.vector import find_faces, plane_selector, surface_operator, volume_operators

RHO, MASS = 2700.0, 211.0
CENTRE, SIZE = np.array([0.0, -0.5, 0.0]), np.array([8.0, 3.0, 2.0])
LOWER, UPPER = CENTRE - SIZE / 2, CENTRE + SIZE / 2
POSITIONS = np.array([[0.0, -0.5, 0.0], [2.5, 0.2, 0.4], [-3.2, -1.7, -0.6]])  # last: 0.2 h from walls
FACTOR = (4.0 * np.pi / 3.0) * GRAVITATIONAL_CONSTANT * RHO * MASS
OPTIONS = dict(mass=MASS, outer_radius=100.0, near_radius=2.5, subdivisions=4)


@pytest.fixture(scope="module")
def grid():
    return box_elements([-6.0] * 3, [6.0] * 3, 1.0)


def _run(tmp_path, grid, field, **extra):
    files = write_box_files(tmp_path, *grid, field, n_times=2, rho=RHO)
    return run_vector_nn(**files, positions=POSITIONS, exclude_box=(LOWER, UPPER), cavity_box=(LOWER, UPPER),
                         surface_terms=("cavern",), time_chunk_size=1, **OPTIONS, **extra)


def test_uniform_field_gives_the_coupling_matrices(tmp_path, grid):
    cuboid_coupling_matrix = pytest.importorskip("seisnn.analysis.coupling").cuboid_coupling_matrix
    xi = np.array([1.0, 2.0, 3.0]) * 1e-6
    run = _run(tmp_path, grid, lambda x, t: np.broadcast_to(xi * (t + 1), x.shape), local_displacement=False)
    assert run.excluded_elements == 48 and run.faces["cavern"] == 2 * (8 * 3 + 8 * 2 + 3 * 2)
    # The displacement is stored in float32; the position 0.2 h from a wall is the hardest.
    for index, (position, tolerance) in enumerate(zip(POSITIONS, (2e-6, 2e-6, 1e-5))):
        cuboid = cuboid_coupling_matrix(position, CENTRE, SIZE)
        box = cuboid_coupling_matrix(position, [0.0, 0.0, 0.0], [12.0, 12.0, 12.0])
        wall = -FACTOR * cuboid @ xi
        total = FACTOR * (box - cuboid) @ xi
        for t in range(2):
            np.testing.assert_allclose(run.surface["cavern"][index, :, t], (t + 1) * wall,
                                       rtol=0, atol=tolerance * np.abs(wall).max())
            np.testing.assert_allclose(run.dipole[index, :, t], (t + 1) * total, rtol=0,
                                       atol=tolerance * np.abs(total).max())
            np.testing.assert_allclose(run.bulk[index, :, t], 0.0, atol=1e-12 * np.abs(total).max())


def test_dipole_equals_bulk_plus_all_surface_terms(tmp_path, grid):
    rng = np.random.default_rng(4)
    gradient = rng.normal(size=(3, 3)) * 1e-7
    offset = rng.normal(size=3) * 1e-6

    def field(x, t):
        return (x @ gradient.T + offset) * (1.0 + t)

    run = _run(tmp_path, grid, field)
    coordinates = grid[0]
    keep = ~np.all((coordinates.mean(axis=1) > LOWER) & (coordinates.mean(axis=1) < UPPER), axis=1)
    coordinates = coordinates[keep]
    density = np.full(coordinates.shape[:2], RHO)
    outer = [find_faces(f"box{axis}{side}", coordinates, density, plane_selector(axis, side * 6.0, 1e-9))
             for axis in range(3) for side in (-1, 1)]
    for index, position in enumerate(POSITIONS):
        boundary = sum(
            np.einsum("ifabj,fabj->i", surface_operator(faces, location=position, **OPTIONS),
                      field(faces.coordinates, 0))
            for faces in outer
        )
        expected = run.bulk[index, :, 0] + run.surface["cavern"][index, :, 0] + boundary
        assert np.abs(run.bulk[index, :, 0]).max() > 0.05 * np.abs(run.dipole[index, :, 0]).max()
        np.testing.assert_allclose(run.dipole[index, :, 0], expected, rtol=0,
                                   atol=3e-6 * np.abs(run.dipole[index, :, 0]).max())


def test_refinement_matters_near_the_wall(grid):
    coordinates, _ = grid
    keep = ~np.all((coordinates.mean(axis=1) > LOWER) & (coordinates.mean(axis=1) < UPPER), axis=1)
    coordinates = coordinates[keep]
    weights = native_gll_geometry(coordinates)[0]
    density = np.full(coordinates.shape[:2], RHO)
    _, _, close = volume_operators(coordinates=coordinates, weights=weights, density=density,
                                   location=POSITIONS[2], **OPTIONS)
    assert close["near_gll_vs_refined"] > 0.01  # the plain GLL rule is off by percent 0.2 h from a wall


def test_local_displacement_and_batching(tmp_path, grid):
    xi = np.array([1.0, -2.0, 0.5]) * 1e-6
    files = write_box_files(tmp_path, *grid, lambda x, t: np.broadcast_to(xi * (t + 1), x.shape), n_times=3, rho=RHO)
    common = dict(positions=POSITIONS, exclude_box=(LOWER, UPPER), cavity_box=(LOWER, UPPER),
                  surface_terms=("cavern",), local_displacement=True, time_chunk_size=2, **OPTIONS)
    single = run_vector_nn(**files, **common)
    batched = run_vector_nn(**files, memory_gb=1e-6, cache_dir=tmp_path, **common)
    np.testing.assert_allclose(single.local_displacement[:, :, 2], np.tile(3 * xi, (3, 1)), rtol=1e-6)
    np.testing.assert_allclose(batched.dipole, single.dipole, rtol=1e-12, atol=0)
    np.testing.assert_allclose(batched.surface["cavern"], single.surface["cavern"], rtol=1e-12, atol=0)
    # Later batches read the divergence from a float32 cache.
    np.testing.assert_allclose(batched.bulk, single.bulk, rtol=0, atol=1e-6 * np.abs(single.dipole).max())


def test_test_mass_in_rock_is_rejected(tmp_path, grid):
    files = write_box_files(tmp_path, *grid, lambda x, t: np.zeros_like(x), n_times=1, rho=RHO)
    with pytest.raises(ValueError, match="not in the void"):
        run_vector_nn(**files, positions=POSITIONS[:1], **OPTIONS)


def test_interface_term_closes_the_dipole_of_a_layered_box(tmp_path, grid):
    """Two densities (z > 0 lighter): for a uniform displacement the dipole is the cavity wall, the
    interface (both sides: density jump times xi . n) and the outer faces."""
    import h5py

    from seisnn.nn.vector import planes_selector

    xi = np.array([0.5, -1.0, 2.0]) * 1e-6
    files = write_box_files(tmp_path, *grid, lambda x, t: np.broadcast_to(xi, x.shape), n_times=1, rho=RHO)
    coordinates, corners = grid
    upper_layer = corners.mean(axis=1)[:, 2] > 0.0
    with h5py.File(files["mesh_file"], "r+") as mesh:
        data = mesh["MODEL/data"][...]
        data[upper_layer, 0, :] = 2000.0
        mesh["MODEL/data"][...] = data
    run = run_vector_nn(**files, positions=POSITIONS[1:], exclude_box=(LOWER, UPPER), cavity_box=(LOWER, UPPER),
                        surface_terms=("cavern", "interfaces"), interfaces_z=(0.0,), time_chunk_size=1, **OPTIONS)
    keep = ~np.all((coordinates.mean(axis=1) > LOWER) & (coordinates.mean(axis=1) < UPPER), axis=1)
    kept = coordinates[keep]
    density = np.where(kept.mean(axis=1)[:, 2:3] > 0.0, 2000.0, RHO) * np.ones(kept.shape[:2])
    outer = [find_faces(f"box{axis}{side}", kept, density, plane_selector(axis, side * 6.0, 1e-9))
             for axis in range(3) for side in (-1, 1)]
    interface = find_faces("interfaces", kept, density, planes_selector(2, (0.0,), 1e-9))
    assert run.faces["interfaces"] == interface.size == 2 * (12 * 12 - 8 * 3)  # both sides, minus the cavity
    for index, position in enumerate(POSITIONS[1:]):  # not the centre: z = 0 lies on the interface
        boundary = sum(np.einsum("ifabj,fabj->i", surface_operator(faces, location=position, **OPTIONS),
                                 np.broadcast_to(xi, faces.coordinates.shape)) for faces in outer)
        expected = run.surface["cavern"][index, :, 0] + run.surface["interfaces"][index, :, 0] + boundary
        assert np.abs(run.surface["interfaces"][index, :, 0]).max() > 0.05 * np.abs(expected).max()
        np.testing.assert_allclose(run.dipole[index, :, 0], expected, rtol=0,
                                   atol=3e-6 * np.abs(run.dipole[index, :, 0]).max())


def test_sphere_wall_selector():
    from seisnn.nn.vector import sphere_wall_selector

    centre, radius = np.array([1.0, 2.0, -3.0]), 20.0
    angles = np.linspace(0.1, 0.3, 5)
    a, b = np.meshgrid(angles, angles, indexing="ij")
    on_wall = centre + radius * np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], axis=-1)
    chord = centre + 0.999 * (on_wall - centre)  # interior GLL points of a flat face lie just inside
    outside = centre + 1.05 * (on_wall - centre)
    selected = sphere_wall_selector(centre, radius, 1e-6)(np.stack([on_wall, chord, outside]))
    assert selected.tolist() == [True, True, False]


def test_public_function_equals_the_engine(tmp_path, grid):
    """seisnn.nn_force_vectors gives the engine's arrays bit for bit, one channel per position and component."""
    import seisnn

    files = write_box_files(tmp_path, *grid, lambda c, t: np.stack(
        [np.sin(c[..., 0] + t), np.cos(c[..., 1]), c[..., 2] * (t + 1.0)], axis=-1), n_times=2, rho=RHO)
    engine = run_vector_nn(**files, positions=POSITIONS, exclude_box=(LOWER, UPPER), cavity_box=(LOWER, UPPER),
                           surface_terms=("cavern",), local_displacement=True, time_chunk_size=1, **OPTIONS)
    cuboid = seisnn.Cuboid(center=CENTRE, size=SIZE, fill="crust")
    with seisnn.open_volume(files["volume_file"], files["mesh_file"], files["metadata_file"]) as vol:
        forces = seisnn.nn_force_vectors(vol, positions=POSITIONS, mass=MASS, outer_radius=100.0,
                                         near_field=seisnn.Gated(radius=2.5, subdivisions=4), cavity=cuboid,
                                         exclude_cavity=True, surface_terms=("cavern",), local_displacement=True,
                                         time_chunk_size=1, names=["a", "b", "c"])
    n = engine.times.size
    assert forces.names[:3] == ["a_x", "a_y", "a_z"] and forces.attrs["excluded_elements"] == engine.excluded_elements
    assert np.array_equal(forces.dipole, engine.dipole.reshape(-1, n))
    assert np.array_equal(forces.bulk, engine.bulk.reshape(-1, n))
    assert np.array_equal(forces.extra["surface_cavern"], engine.surface["cavern"].reshape(-1, n))
    assert np.array_equal(forces.extra["local_displacement"], engine.local_displacement.reshape(-1, n))


def test_excluding_the_fill_block_equals_excluding_the_box(tmp_path, grid):
    """An imported mesh marks the crust-filled cavity as an Exodus element block; leaving that block out
    gives the same integral as leaving the box out."""
    import h5py

    rng = np.random.default_rng(7)
    gradient, offset = rng.normal(size=(3, 3)) * 1e-7, rng.normal(size=3) * 1e-6
    files = write_box_files(tmp_path, *grid, lambda x, t: (x @ gradient.T + offset) * (1.0 + t), n_times=2,
                            rho=RHO)
    corners = grid[1]
    inside = np.all((corners.mean(axis=1) > LOWER) & (corners.mean(axis=1) < UPPER), axis=1)
    with h5py.File(files["mesh_file"], "a") as handle:
        dataset = handle.create_dataset("MODEL/element_data", data=np.where(inside, 2.0, 1.0)[:, None])
        dataset.attrs["DIMENSION_LABELS"] = np.array(["element", "[ element_block_index ]"], dtype=object)
    common = dict(positions=POSITIONS, local_displacement=True, time_chunk_size=1, **OPTIONS)
    by_box = run_vector_nn(**files, exclude_box=(LOWER, UPPER), **common)
    by_block = run_vector_nn(**files, exclude_block=2, **common)
    assert by_block.excluded_elements == by_box.excluded_elements == 48
    np.testing.assert_array_equal(by_block.dipole, by_box.dipole)
    np.testing.assert_array_equal(by_block.local_displacement, by_box.local_displacement)
    with pytest.raises(ValueError, match="no elements in element block 3"):
        run_vector_nn(**files, exclude_block=3, **common)
