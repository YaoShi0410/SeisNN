"""seisnn.meshing.cuboid_cavern_mesh: a small box refined around a cuboid, with and without the cavern."""

import json

import h5py
import numpy as np
import pytest

import seisnn
from helpers import require_salvus
from seisnn import meshing

MATERIALS = [{"name": "crust", "vp": 5000.0, "vs": 3000.0, "rho": 2700.0}]
COMMON = dict(lower=[0.0, 0.0, -90.0], upper=[180.0, 180.0, 0.0], base_size=22.5, wall_size=2.5, margins=[15.0, 5.0],
              materials=MATERIALS)


def _centroids(path):
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["MODEL/coordinates"]).mean(axis=1)


def test_grid_rules():
    cuboid = seisnn.Cuboid(center=[90.0, 90.0, -45.0], size=[20.0, 10.0, 5.0])
    with pytest.raises(ValueError, match="whole multiples"):
        meshing.cuboid_cavern_mesh(**dict(COMMON, base_size=25.0), cavity=cuboid, directory="unused")
    with pytest.raises(ValueError, match="wall_size grid"):
        meshing.cuboid_cavern_mesh(**dict(COMMON, wall_size=4.0), cavity=cuboid, directory="unused")


def test_cavern_and_no_cavern_share_the_rock_elements(tmp_path):
    require_salvus()
    summaries = {}
    for fill in ("void", "crust"):
        cuboid = seisnn.Cuboid(center=[90.0, 90.0, -45.0], size=[20.0, 10.0, 5.0], fill=fill)
        summaries[fill] = meshing.cuboid_cavern_mesh(**COMMON, cavity=cuboid, directory=tmp_path / fill)
    cavern, filled = summaries["void"], summaries["crust"]
    # 20 x 10 x 5 m cuboid of 2.5 m cubes: 8 x 4 x 2 = 64 elements, tiled exactly.
    assert cavern["cuboid"]["elements"] == 64 and cavern["cuboid"]["elements_crossing_walls"] == 0
    assert np.isclose(cavern["cuboid"]["volume_m3"], 1000.0)
    assert filled["hexahedra"] == cavern["hexahedra"] + 64
    assert "cavern" in cavern["salvus"]["side_sets"] and "cavern" not in filled["salvus"]["side_sets"]
    assert {"x0", "x1", "y0", "y1", "z0", "z1"} <= set(cavern["salvus"]["side_sets"])
    assert cavern["validation"]["non_positive_jacobian_count"] == 0
    void, crust = _centroids(tmp_path / "void" / "mesh.h5"), _centroids(tmp_path / "crust" / "mesh.h5")
    inside = np.all((crust > [80.0, 85.0, -47.5]) & (crust < [100.0, 95.0, -42.5]), axis=1)
    order = lambda c: c[np.lexsort(c.T)]  # noqa: E731
    np.testing.assert_allclose(order(crust[~inside]), order(void), atol=1e-9)
    properties = json.loads((tmp_path / "void" / "mesh_properties.json").read_text())
    assert properties["side_sets"]["cavern"] == 2 * (8 * 4 + 8 * 2 + 4 * 2)  # one facet per wall face
