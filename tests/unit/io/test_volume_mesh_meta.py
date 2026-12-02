"""seisnn.io readers on synthetic Salvus-like files."""

import json

import h5py
import numpy as np
import pytest
from helpers import write_synthetic_mesh, write_synthetic_meta, write_synthetic_volume

from seisnn.io.meta import read_time_axis, read_timing
from seisnn.io.salvus_mesh import parameter_names, read_medium_summary
from seisnn.io.volume import read_volume_header, validate_hdf5, validate_volume_layout


def test_valid_volume_layout(tmp_path):
    path = write_synthetic_volume(tmp_path / "v.h5", n_times=4)
    with h5py.File(path, "r") as handle:
        displacement, coordinates = validate_volume_layout(handle)
        assert displacement.shape == (4, 2, 3, 128)
        assert coordinates.dtype == np.float64 and coordinates.shape == (2, 125, 3)
    header = read_volume_header(path)
    assert (header.n_times, header.n_elements, header.points_per_element, header.storage_points) == (4, 2, 125, 128)
    assert header.salvus_version == "2026.5.0"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"drop": "volume/displacement"}, "missing"),
        ({"components": 2}, "three displacement components"),
        ({"storage": 100}, "shorter than coordinates"),
    ],
)
def test_invalid_volume_layout(tmp_path, kwargs, message):
    path = write_synthetic_volume(tmp_path / "v.h5", **kwargs)
    with h5py.File(path, "r") as handle, pytest.raises(ValueError, match=message):
        validate_volume_layout(handle)


def test_validate_hdf5(tmp_path):
    with pytest.raises(RuntimeError):
        validate_hdf5(tmp_path / "absent.h5", "volume")
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w"):
        pass
    with pytest.raises(RuntimeError, match="no root objects"):
        validate_hdf5(empty, "volume")
    validate_hdf5(write_synthetic_volume(tmp_path / "v.h5"), "volume")


def test_parameter_names_and_medium_summary(tmp_path):
    homogeneous = write_synthetic_mesh(tmp_path / "m1.h5")
    with h5py.File(homogeneous, "r") as handle:
        assert parameter_names(handle["MODEL/data"]) == ["RHO", "VP", "VS"]
    flag, rho, vp, message = read_medium_summary(homogeneous)
    assert (flag, rho, vp) == (True, 2700.0, 3000.0), message
    varying = write_synthetic_mesh(tmp_path / "m2.h5", rho=(2500.0, 2700.0))
    flag, rho, _, message = read_medium_summary(varying)
    assert flag is False and rho is None and "RHO" in message


def test_time_axis_and_sources(tmp_path):
    meta = write_synthetic_meta(
        tmp_path / "meta.json", start=0.5, dt=0.001, steps=20,
        sources=[{"location": [1.0, 2.0, 3.0], "source_time_function": {"time_shift_in_seconds": 1.0}}],
    )
    expected = 0.5 + np.arange(5, dtype=np.float64) * (0.001 * 20)
    np.testing.assert_array_equal(read_time_axis(meta, 5), expected)
    times, sources = read_timing(meta, 5)
    np.testing.assert_array_equal(times, expected)
    assert len(sources) == 1 and sources[0][1] == 1.0
    with pytest.raises(FileNotFoundError):
        read_time_axis(tmp_path / "absent.json", 5)
    broken = json.loads(meta.read_text())
    broken["forward_run_input"]["output"]["volume_data"]["sampling_interval_in_time_steps"] = 0
    meta.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        read_time_axis(meta, 5)
