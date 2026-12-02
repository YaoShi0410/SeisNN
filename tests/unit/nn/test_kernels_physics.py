"""Physics sanity checks of the NN kernels on a symmetric synthetic mesh."""

import h5py
import numpy as np
from helpers import write_structured_volume

import seisnn


def test_uniform_displacement_gives_zero_bulk_and_cancelling_dipole(tmp_path):
    # A cubic-symmetric point set around the test mass: for a uniform displacement
    # the dipole kernel sum vanishes by symmetry and the divergence is zero.
    paths = write_structured_volume(tmp_path, n=6, h=10.0, uniform=(1.0, 0.0, 0.0))
    with seisnn.open_volume(paths["volume"], paths["mesh"], paths["meta"]) as vol:
        run = seisnn.nn_forces(vol, positions=np.zeros((1, 3)), directions=[[1.0, 0.0, 0.0]], mass=211.0,
                               near_field=seisnn.Shell(inner_radius=5.0), outer_radius=25.0, time_chunk_size=2)
    # Scale of individual contributions: G M rho sum(w / r^3).
    scale = 6.67430e-11 * 211.0 * 2700.0 * 4.0 * np.pi * np.log(25.0 / 5.0)
    assert np.max(np.abs(run.bulk)) < 1e-12 * scale
    assert np.max(np.abs(run.dipole)) < 1e-10 * scale


def test_dipole_sign_for_displaced_material(tmp_path):
    # Material on the +x side displaced towards +x pulls the test mass less:
    # the force along +x from a +x displacement of a +x shell sector is negative
    # (d.u - 3 (u.e)(d.e) = 1 - 3 = -2 on the axis).
    paths = write_structured_volume(tmp_path, n=6, h=10.0, uniform=(1.0, 0.0, 0.0))
    with h5py.File(paths["volume"], "r+") as handle:
        coords = handle["coordinates_ELASTIC"][()]
        on_axis = (coords[..., 0] > 10.0) & (np.abs(coords[..., 1]) < 1e-9) & (np.abs(coords[..., 2]) < 1e-9)
        keep = np.zeros(handle["volume/displacement"].shape, dtype=bool)
        keep[:, :, 0, :125] = on_axis[None]
        handle["volume/displacement"][...] = np.where(keep, 1.0, 0.0).astype(np.float32)
    with seisnn.open_volume(paths["volume"], paths["mesh"], paths["meta"]) as vol:
        run = seisnn.nn_forces(vol, positions=np.zeros((1, 3)), directions=[[1.0, 0.0, 0.0]], mass=1.0,
                               near_field=seisnn.Shell(inner_radius=5.0), outer_radius=25.0, time_chunk_size=5)
    assert np.all(run.dipole < 0.0)
