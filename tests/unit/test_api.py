"""The public kernel API: Volume, near-field and cavity classes, checks, the synthetic quickstart, cluster scripts."""

import numpy as np
import pytest
from helpers import write_structured_volume

import seisnn
from seisnn import cluster
from seisnn.analysis.analytic import plane_wave_predictions
from seisnn.constants import GRAVITATIONAL_CONSTANT
from seisnn.examples import gll_box, plane_wave_volume


def test_near_field_and_cavity_factories():
    assert seisnn.near_field(kind="affine", inner_radius=10.0) == seisnn.Affine(inner_radius=10.0)
    assert seisnn.near_field("gated").radius == 10.0
    with pytest.raises(TypeError):
        seisnn.near_field("shell", inner_radius=1.0, regularization_radius="auto")   # not a Shell option
    with pytest.raises(ValueError):
        seisnn.near_field("magic")
    cuboid = seisnn.cavity("cuboid", center=[0, 0, 0], size=[2, 4, 6])
    assert np.array_equal(cuboid.lower, [-1, -2, -3]) and cuboid.contains([[0.9, 1.9, 2.9]]).all()
    with pytest.raises(ValueError):
        seisnn.Cuboid(center=[0, 0, 0], size=[1, 1, 1], fill="water")


def test_volume_from_files_and_arrays_agree(tmp_path):
    paths = write_structured_volume(tmp_path, n=4, h=10.0, n_times=4)
    common = dict(positions=[[0.0, 0.0, 0.0]], directions=[[1.0, 0.0, 0.0]], mass=211.0, outer_radius=18.0,
                  near_field=seisnn.Shell(inner_radius=4.0), time_chunk_size=3)
    with seisnn.open_volume(paths["volume"], paths["mesh"], paths["meta"]) as vol:
        on_disk = seisnn.nn_forces(vol, **common)
        density, displacement = vol.density(), np.asarray(vol.displacement)
        times = vol.times
    in_memory = seisnn.nn_forces(seisnn.Volume.from_arrays(paths["coordinates"], displacement, density, times),
                                 **common)
    assert np.array_equal(on_disk.dipole, in_memory.dipole) and np.array_equal(on_disk.bulk, in_memory.bulk)
    assert on_disk.attrs["strategy"] == "shell" and on_disk.attrs["inputs"]["mesh"].endswith("mesh.h5")
    with pytest.raises(FileNotFoundError):
        seisnn.open_volume(tmp_path / "missing.h5", paths["mesh"], paths["meta"])


def test_nn_check_reads_no_wavefield_and_gives_diagnostics(tmp_path):
    paths = write_structured_volume(tmp_path, n=4, h=10.0)
    with seisnn.open_volume(paths["volume"], paths["mesh"], paths["meta"]) as vol:
        report = seisnn.nn_check(vol, positions=[[1.0, 2.0, 0.5]], directions=[[0.0, 0.0, 1.0]], outer_radius=15.0,
                                 near_field=seisnn.Affine(inner_radius=3.0, regularization_radius=5.0))
    (entry,) = report["diagnostics"]
    assert entry["selected"] > 0 and entry["regularization_radius"] == 5.0 and report["n_elements"] == 64


def test_roi_mask_covers_the_nn_sphere():
    coordinates = gll_box([0.0, 0.0, 0.0], [100.0, 100.0, 100.0], 10.0, order=1)  # 8 corner points per element
    corners = coordinates
    mask = seisnn.roi_mask(corners, center=[50, 50, 50], radius=30.0, nn_positions=[[50, 50, 50]], nn_radius=10.0)
    assert mask.dtype == bool and 0 < mask.sum() < mask.size
    with pytest.raises(ValueError, match="misses"):
        seisnn.roi_mask(corners, center=[50, 50, 50], radius=12.0, nn_positions=[[50, 50, 50]], nn_radius=30.0)


def test_plane_wave_quickstart_matches_the_predictions():
    """Plane P wave, 5 Hz (600 m wavelength) inside a 900 m sphere: bulk ~ 4 pi G rho M xi, total ~ 8 pi / 3."""
    vol = plane_wave_volume(half_width=1000.0, element_size=100.0, frequency=5.0,
                            times=np.arange(-0.6, 0.6001, 0.02))
    forces = seisnn.nn_forces(vol, positions=[[0.0, 0.0, 0.0]], directions=[[1.0, 0.0, 0.0]], mass=211.0,
                              outer_radius=900.0, near_field=seisnn.Affine(inner_radius=10.0))
    predicted = plane_wave_predictions(forces.extra["local_displacement"][0], GRAVITATIONAL_CONSTANT * 2700.0 * 211.0)
    def misfit(values, reference):
        return np.max(np.abs(values - reference)) / np.max(np.abs(reference))
    assert misfit(forces.bulk[0], predicted["bulk"]) < 0.06
    assert misfit(forces.dipole[0], predicted["bulk+cavern"]) < 0.04


def test_batch_script():
    text = cluster.batch_script("03_nn.py", args=["--volume", "/scratch/v.h5", "--output", "results.h5"],
                                remote_dir="/work/run", python="/venv/bin/python",
                                slurm={"partition": "booster", "time": "01:00:00"}, modules=["Python/3.12"])
    lines = text.splitlines()
    assert lines[0] == "#!/bin/bash" and "#SBATCH --partition=booster" in lines
    assert "#SBATCH --output=/work/run/job.log" in lines
    assert lines.index("module load Python/3.12") < lines.index("set -euo pipefail")
    assert lines[-1] == "/venv/bin/python 03_nn.py --volume /scratch/v.h5 --output results.h5"
