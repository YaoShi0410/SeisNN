"""results.h5 round trip, save_forces and load_forces."""

import numpy as np
import pytest

from seisnn.io.results import Forces, load_forces, read_results, save_forces, write_results


def make_forces(n_masses=2, n_times=7):
    rng = np.random.default_rng(1)
    return Forces(
        time=np.arange(n_times) * 0.02,
        dipole=rng.normal(size=(n_masses, n_times)),
        bulk=rng.normal(size=(n_masses, n_times)),
        names=[f"TM{i}" for i in range(n_masses)],
        positions=rng.normal(size=(n_masses, 3)),
        orientations=np.eye(3)[:n_masses],
        mass_kg=211.0,
        extra={"local_displacement": rng.normal(size=(n_masses, n_times))},
        attrs={"strategy": "affine", "outer_radius_m": 2000.0, "inputs": {"mesh": "x.h5"}},
    )


def test_round_trip(tmp_path):
    forces = make_forces()
    path = tmp_path / "run" / "results.h5"
    write_results(path, forces)
    back = read_results(path)
    for name in ("time", "dipole", "bulk", "positions", "orientations", "mass_kg"):
        np.testing.assert_array_equal(getattr(back, name), getattr(forces, name))
    np.testing.assert_array_equal(back.extra["local_displacement"], forces.extra["local_displacement"])
    assert back.names == forces.names
    assert back.attrs["strategy"] == "affine" and back.attrs["source_normalization"] == "1 N"
    with pytest.raises(FileExistsError):
        write_results(path, forces)
    assert not any(p.name.endswith(".part") for p in path.parent.iterdir())


def test_forces_shape_checks():
    forces = make_forces()
    with pytest.raises(ValueError):
        Forces(time=forces.time[:-1], dipole=forces.dipole, bulk=forces.bulk, names=forces.names,
               positions=forces.positions, orientations=forces.orientations, mass_kg=211.0)
    with pytest.raises(ValueError):
        Forces(time=forces.time, dipole=forces.dipole, bulk=forces.bulk[:1], names=forces.names,
               positions=forces.positions, orientations=forces.orientations, mass_kg=211.0)


def test_save_and_load_forces(tmp_path):
    forces = make_forces()
    path = save_forces(tmp_path / "nn" / "results.h5", forces, config={"run": "x", "nn": {"outer_radius": 2000.0}},
                       inputs={})
    back = load_forces(path)
    np.testing.assert_array_equal(back.dipole, forces.dipole)
    assert back.attrs["config"] == {"run": "x", "nn": {"outer_radius": 2000.0}}
    assert "seisnn_version" in back.attrs["provenance"] and back.attrs["inputs"] == {}
    with pytest.raises(FileExistsError):
        save_forces(path, forces)
