"""seisnn.meshing.exodus_mesh: an imported two-block Exodus mesh around a meshed cavern, fill void/crust.

A structured 10 m hex grid of 180 x 180 x 90 m in two element blocks: block 0 is the
rock, block 1 the 40 x 20 x 20 m cavern interior. ``fill="void"`` removes block 1
(traction-free walls), ``fill="crust"`` keeps it as rock.
"""

import json

import h5py
import meshio
import numpy as np
import pytest

import seisnn
from helpers import REPO_ROOT, load_script, require_paths, require_salvus
from seisnn import meshing
from seisnn.mesh.exodus import add_salvus_coordinate_variables

pytestmark = [pytest.mark.salvus]

LOWER, UPPER = np.array([70.0, 80.0, -50.0]), np.array([110.0, 100.0, -30.0])
MATERIALS = [{"name": "crust", "vp": 5000.0, "vs": 3000.0, "rho": 2700.0}]
DOMAIN = dict(lower=[0.0, 0.0, -90.0], upper=[180.0, 180.0, 0.0])
TEST_MASS = [[90.0, 90.0, -48.0]]   # 2 m above the cavern floor


def write_two_block_exodus(path):
    h = 10.0
    counts = (18, 18, 9)
    axes = [np.arange(n + 1) * h for n in counts]
    axes[2] = axes[2] - 90.0
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def node(i, j, k):
        return (i * (counts[1] + 1) + j) * (counts[2] + 1) + k

    cells = np.array([[node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
                       node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)]
                      for i in range(counts[0]) for j in range(counts[1]) for k in range(counts[2])])
    centroids = points[cells].mean(axis=1)
    fill = np.all((centroids > LOWER) & (centroids < UPPER), axis=1)
    meshio.write(path, meshio.Mesh(points, [("hexahedron", cells[~fill]), ("hexahedron", cells[fill])]),
                 file_format="exodus")
    add_salvus_coordinate_variables(path)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    require_salvus()
    folder = tmp_path_factory.mktemp("mesh_cavity")
    write_two_block_exodus(folder / "two_blocks.e")
    summaries = {}
    for fill in ("void", "crust"):
        summaries[fill] = meshing.exodus_mesh(
            exodus_file=folder / "two_blocks.e", **DOMAIN, materials=MATERIALS, fill_block=1, fill=fill,
            expected={"nodes": 3610, "elements": 2916, "element_blocks": {0: 2900, 1: 16}}, directory=folder / fill)
    return folder, summaries


def _corners(path):
    with h5py.File(path, "r") as handle:
        return np.asarray(handle["MODEL/coordinates"])


def test_void_and_crust_share_the_rock_elements(meshes):
    folder, summaries = meshes
    void, crust = summaries["void"], summaries["crust"]
    assert crust["hexahedra"] == void["hexahedra"] + 16 == 2916
    assert void["fill"]["elements"] == crust["fill"]["elements"] == 16
    # 4 x 2 x 2 fill elements: one wall facet per exposed face.
    assert void["fill"]["cavern_faces"] == 2 * (4 * 2 + 4 * 2 + 2 * 2) and crust["fill"]["cavern_faces"] == 0
    assert "cavern" in void["salvus"]["side_sets"] and "cavern" not in crust["salvus"]["side_sets"]
    assert "remainder_side_set" not in void["salvus"]["side_sets"]
    rock = _corners(folder / "void" / "mesh.h5").mean(axis=1)
    full = _corners(folder / "crust" / "mesh.h5").mean(axis=1)
    inside = np.all((full > LOWER) & (full < UPPER), axis=1)
    order = lambda c: c[np.lexsort(c.T)]  # noqa: E731
    np.testing.assert_allclose(order(full[~inside]), order(rock), atol=1e-9)
    properties = json.loads((folder / "void" / "mesh_properties.json").read_text())
    assert properties["failures"] == [] and properties["side_sets"]["cavern"] == 40


def test_salvus_accepts_both_meshes_and_the_fill_is_left_out_of_the_nn(meshes):
    folder, _ = meshes
    # Any case's 02_simulate.py builds the Salvus input the same way.
    scripts = sorted((REPO_ROOT / "cases").glob("*/*/02_simulate.py"))
    require_paths(*scripts[:1] or [REPO_ROOT / "cases" / "<a case>" / "02_simulate.py"])
    simulate = load_script(scripts[0], "case_simulate")
    cfg = {
        "domain": DOMAIN, "test_masses": {"positions": TEST_MASS}, "nn": {"outer_radius": 40.0},
        "simulation": {
            "site": "local", "start_time": 0.0, "end_time": 0.1, "time_step": None, "polynomial_order": 4,
            "source": {"position": [20.0, 20.0, 0.0], "force": [0.0, 0.0, 1.0]},
            "wavelet": {"frequency": 5.0, "time_shift": 0.05}, "attenuation": None,
            "absorbing": {"side_sets": ["x0", "x1", "y0", "y1", "z0"], "width": 20.0, "taper_amplitude": 1.0},
            "volume_output": {"filename": "volume_output.h5", "sampling_frequency": 50.0,
                              "roi": {"center": [90.0, 90.0, -40.0], "radius": 80.0}},
        },
    }
    for fill, elements in (("void", 2900), ("crust", 2916)):
        _, summary, _ = simulate.simulation_input(cfg, folder / fill / "mesh.h5")
        assert summary["elements"] == elements
        # The test mass 2 m above the floor: in the void, or in the crust fill, which is left out.
        (report,) = seisnn.near_field_check(folder / fill / "mesh.h5", positions=TEST_MASS,
                                            near_field=seisnn.Gated(radius=5.0),
                                            exclude_block=1 if fill == "crust" else None)
        assert report["location_m"] == TEST_MASS[0] and np.isclose(report["nearest_rock_point_m"], 2.0)


def test_crust_needs_the_fill_block(tmp_path):
    with pytest.raises(ValueError, match="needs fill_block"):
        meshing.exodus_mesh(exodus_file=tmp_path / "x.e", **DOMAIN, materials=MATERIALS, fill="crust",
                            directory=tmp_path)
