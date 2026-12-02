"""Cubit builder (seisnn.meshing.cubit_sphere_mesh): checks, parameters sent to Cubit, the Exodus rewrite."""

import math

import netCDF4
import numpy as np
import pytest

import seisnn
from helpers import require_salvus
from seisnn import meshing
from seisnn.mesh import cubit_remote
from seisnn.mesh.cubit_remote import cavity_wall_size, cubit_mesh_properties, read_exodus_hexes, write_salvus_exodus

SPHERE = seisnn.Sphere(center=[0.0, 0.0, -150.0], radius=20.0)
COMMON = dict(lower=[-300.0, -300.0, -300.0], upper=[300.0, 300.0, 0.0], sphere=SPHERE, base_size=300.0,
              inner_half_width=100.0, refine_top_slab=True, interfaces_z=[-50.0], block_names=["sediment", "crust"],
              host="cubit-host", executable="/opt/cubit/coreform_cubit", remote_dir="/scratch/cubit/tiny/run")


def test_cubit_rules(tmp_path):
    with pytest.raises(ValueError, match="must not cross a layer interface"):
        meshing.cubit_sphere_mesh(**dict(COMMON, inner_half_width=120.0), directory=tmp_path)
    with pytest.raises(ValueError, match="inside the domain"):
        meshing.cubit_sphere_mesh(**dict(COMMON, inner_half_width=160.0, interfaces_z=[], block_names=["c"]),
                                  directory=tmp_path)
    with pytest.raises(ValueError, match="exceed the cavity radius"):
        meshing.cubit_sphere_mesh(**dict(COMMON, inner_half_width=10.0), directory=tmp_path)
    with pytest.raises(ValueError, match="one name per layer"):
        meshing.cubit_sphere_mesh(**dict(COMMON, block_names=["crust"]), directory=tmp_path)


def test_cubit_parameters(tmp_path, monkeypatch):
    """The parameters passed to the remote build (no ssh: run_cubit is replaced)."""
    sent = {}

    def fake_run_cubit(parameters, **kwargs):
        sent.update(parameters=parameters, **kwargs)
        raise RuntimeError("stop after the parameters")

    monkeypatch.setattr(cubit_remote, "run_cubit", fake_run_cubit)
    with pytest.raises(RuntimeError, match="stop after"):
        meshing.cubit_sphere_mesh(**COMMON, directory=tmp_path)
    parameters = sent["parameters"]
    assert parameters["base_size"] == pytest.approx(300.0)
    assert parameters["refine_region_bottom"] == pytest.approx(-250.0)
    assert parameters["interfaces"] == [-50.0]
    assert parameters["block_names"] == ["sediment", "crust"]
    assert (parameters["inner_intervals"], parameters["cavity_refinements"]) == (2, 1)
    assert sent["host"] == "cubit-host" and sent["remote_dir"] == "/scratch/cubit/tiny/run"
    assert cavity_wall_size(radius=20.0, inner_intervals=2, cavity_refinements=1) == pytest.approx(math.pi * 20 / 24)


def _write_cubit_like_exodus(path, points, hexes):
    """Two element blocks in NetCDF3, as Cubit writes them (1-based connectivity)."""
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as dataset:
        dataset.createDimension("num_nodes", len(points))
        for axis, name in enumerate("xyz"):
            dataset.createVariable(f"coord{name}", "f8", ("num_nodes",))[:] = points[:, axis]
        for block, cells in enumerate((hexes[:4], hexes[4:]), start=1):
            dataset.createDimension(f"num_el_in_blk{block}", len(cells))
            dataset.createDimension(f"num_nod_per_el{block}", 8)
            dataset.createVariable(f"connect{block}", "i4", (f"num_el_in_blk{block}", f"num_nod_per_el{block}"))[:] \
                = cells + 1


def _grid(n=2, h=10.0):
    index = lambda i, j, k: i + (n + 1) * (j + (n + 1) * k)  # noqa: E731
    points = np.array([(i * h, j * h, -k * h) for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)])
    hexes = np.array([[index(i, j, k + 1), index(i + 1, j, k + 1), index(i + 1, j + 1, k + 1), index(i, j + 1, k + 1),
                       index(i, j, k), index(i + 1, j, k), index(i + 1, j + 1, k), index(i, j + 1, k)]
                      for k in range(n) for j in range(n) for i in range(n)])
    return points.astype(float), hexes


def test_exodus_rewrite_and_properties(tmp_path):
    points, hexes = _grid()
    _write_cubit_like_exodus(tmp_path / "cubit_mesh.e", points, hexes)
    read_points, read_hexes = read_exodus_hexes(tmp_path / "cubit_mesh.e")
    assert np.array_equal(read_hexes, hexes) and np.allclose(read_points, points)
    assert write_salvus_exodus(cubit_file=tmp_path / "cubit_mesh.e", exodus_file=tmp_path / "mesh.e") == 8
    summary = cubit_mesh_properties(exodus_file=tmp_path / "mesh.e", center=(100.0, 100.0, -100.0), radius=5.0,
                                    properties_file=tmp_path / "mesh_properties.json")
    assert summary["hexahedra"] == 8
    assert summary["min_scaled_jacobian"] == pytest.approx(1.0)
    assert summary["min_edge_m"] == pytest.approx(10.0)
    assert summary["cavity_wall"] == {"facets": 0}

    require_salvus()
    import salvus.namespace as sn

    mesh = sn.UnstructuredMesh.from_exodus(str(tmp_path / "mesh.e"))
    assert mesh.nelem == 8
