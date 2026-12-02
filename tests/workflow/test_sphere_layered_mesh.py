"""seisnn.meshing.layered_sphere_mesh + salvus_mesh: a small layered Gmsh box with a spherical cavity."""

import h5py
import numpy as np
import pytest

import seisnn
from helpers import require_salvus
from seisnn import meshing

MATERIALS = [
    {"name": "sediment", "vp": 2000.0, "vs": 1000.0, "rho": 2500.0, "qp": 100.0, "qs": 50.0},
    {"name": "crust", "vp": 5000.0, "vs": 3000.0, "rho": 2700.0, "qp": 300.0, "qs": 150.0, "top_z": -50.0},
]
SPHERE = seisnn.Sphere(center=[0.0, 0.0, -150.0], radius=20.0)


def test_material_rules(tmp_path):
    with pytest.raises(ValueError, match="decrease strictly"):
        meshing.salvus_mesh(exodus_file="x.e", salvus_file="x.h5",
                            materials=[MATERIALS[0], dict(MATERIALS[1], name="a"), dict(MATERIALS[1], name="b")])
    with pytest.raises(ValueError, match="qp and qs"):
        meshing.salvus_mesh(exodus_file="x.e", salvus_file="x.h5", materials=[{"name": "a", "vp": 1, "vs": 1, "rho": 1}],
                            attenuation={"frequency": 10.0, "reference_frequency": 5.0})
    with pytest.raises(ValueError, match="wall_size and growth_ratio"):
        meshing.layered_sphere_mesh(lower=[0, 0, -1], upper=[1, 1, 0], materials=MATERIALS[:1], frequency=1.0,
                                    elements_per_wavelength=1.0, sphere=SPHERE, directory=tmp_path)


def test_layered_sphere_mesh(tmp_path):
    require_salvus()
    summary = meshing.layered_sphere_mesh(
        lower=[-300.0, -300.0, -300.0], upper=[300.0, 300.0, 0.0], materials=MATERIALS, frequency=10.0,
        elements_per_wavelength=1.0, sphere=SPHERE, wall_size=5.0, precursor_size_factor=1.0, growth_ratio=1.3,
        interface_transition_elements=2.0, elements_across=1, directory=tmp_path)
    assert summary["min_det_jacobian"] > 0.0
    assert summary["layer_sizes_m"] == {"sediment": 50.0, "crust": 300.0}  # sediment capped to 50 m / 1
    salvus = meshing.salvus_mesh(exodus_file=tmp_path / "mesh.e", salvus_file=tmp_path / "mesh.h5",
                                 materials=MATERIALS, sphere=SPHERE,
                                 attenuation={"frequency": 10.0, "reference_frequency": 5.0})
    assert {"cavern", "x0", "x1", "y0", "y1", "z0", "z1"} <= set(salvus["side_sets"])
    assert salvus["cavern_facets"] > 0 and salvus["linear_solids"] > 0
    with h5py.File(tmp_path / "mesh.h5", "r") as handle:
        corners = np.asarray(handle["MODEL/coordinates"])
        label = handle["MODEL/data"].attrs["DIMENSION_LABELS"][1]
        label = label.decode() if isinstance(label, bytes) else str(label)
        labels = [name.strip() for name in label.strip("[] ").split("|")]
        rho = np.asarray(handle["MODEL/data"])[:, labels.index("RHO"), :]
    centroid_z = corners.mean(axis=1)[:, 2]
    assert np.all(rho[centroid_z > -50.0] == 2500.0) and np.all(rho[centroid_z < -50.0] == 2700.0)
    # No element crosses the interface, and none reaches into the sphere.
    assert not np.any((corners[..., 2].max(axis=1) > -50.0 + 1e-6) & (corners[..., 2].min(axis=1) < -50.0 - 1e-6))
    distance = np.linalg.norm(corners - np.array([0.0, 0.0, -150.0]), axis=-1)
    assert distance.min() > 20.0 * (1.0 - 1e-6)
