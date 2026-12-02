"""Cubit mesh builder: the build on a remote Cubit host and the Salvus-readable Exodus.

The mesh itself is made by :mod:`seisnn.mesh.cubit_model`, which runs inside
Coreform Cubit on a remote host.
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).with_name("cubit_model.py")


def cavity_wall_size(*, radius: float, inner_intervals: int, cavity_refinements: int) -> float:
    """Edge length [m] of the wall elements: a quarter of a great circle over 2 x inner_intervals x 3^refinements."""
    return 0.5 * math.pi * radius / (2 * inner_intervals * 3**cavity_refinements)


def run_cubit(parameters: dict, *, host: str, executable: str, remote_dir: str, local_dir: Path) -> dict:
    """Build the mesh on ``host`` in ``remote_dir`` and copy ``mesh.e``, ``build.json`` and ``cubit.log`` back.

    The remote ``mesh.e`` is deleted after the copy (the host's scratch is shared
    and nearly full); the parameters and logs stay there. Returns ``build.json``.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "params.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    (local_dir / "play.py").write_text('exec(open("cubit_model.py").read())\n', encoding="utf-8")
    remote = shlex.quote(remote_dir)
    subprocess.run(["ssh", host, f"mkdir -p {remote}"], check=True)
    subprocess.run(["rsync", "-a", str(SCRIPT), str(local_dir / "params.json"), str(local_dir / "play.py"),
                    f"{host}:{remote_dir}/"], check=True)
    command = (f"cd {remote} && {shlex.quote(executable)} -batch -nographics -nogui -nojournal "
               f"-nooverwritecheck play.py > cubit.log 2>&1; grep -q '^DONE' cubit.log")
    finished = subprocess.run(["ssh", host, command]).returncode == 0
    subprocess.run(["rsync", "-a", f"{host}:{remote_dir}/cubit.log", str(local_dir / "cubit.log")], check=False)
    if not finished:
        log = (local_dir / "cubit.log").read_text(errors="replace") if (local_dir / "cubit.log").is_file() else ""
        errors = [line for line in log.splitlines() if "ERROR" in line or "Error" in line][-10:]
        raise RuntimeError(f"Cubit build on {host}:{remote_dir} failed:\n" + "\n".join(errors))
    subprocess.run(["rsync", "-a", f"{host}:{remote_dir}/mesh.e", f"{host}:{remote_dir}/build.json",
                    str(local_dir) + "/"], check=True)
    subprocess.run(["ssh", host, f"rm -f {remote}/mesh.e"], check=True)
    (local_dir / "cubit_mesh.e").unlink(missing_ok=True)
    (local_dir / "mesh.e").rename(local_dir / "cubit_mesh.e")
    return json.loads((local_dir / "build.json").read_text(encoding="utf-8"))


def read_exodus_hexes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 3), hexes (e, 8))`` of all element blocks of an Exodus file (0-based node indices)."""
    import netCDF4

    with netCDF4.Dataset(path) as dataset:
        points = np.stack([np.asarray(dataset[f"coord{axis}"][:], dtype=np.float64) for axis in "xyz"], axis=1)
        blocks = sorted(name for name in dataset.variables if name.startswith("connect"))
        hexes = np.concatenate([np.asarray(dataset[name][:], dtype=np.int64) - 1 for name in blocks])
    if hexes.shape[1] != 8:
        raise ValueError(f"{path} holds {hexes.shape[1]}-node elements; expected first-order hexahedra")
    return points, hexes


def write_salvus_exodus(*, cubit_file: Path, exodus_file: Path) -> int:
    """Rewrite Cubit's Exodus (NetCDF3) as the Exodus the Salvus reader takes (meshio + coordinate aliases)."""
    import meshio

    from seisnn.mesh.exodus import add_salvus_coordinate_variables

    points, hexes = read_exodus_hexes(cubit_file)
    meshio.write(exodus_file, meshio.Mesh(points=points, cells=[("hexahedron", hexes)]), file_format="exodus")
    add_salvus_coordinate_variables(exodus_file)
    return len(hexes)


def cubit_mesh_properties(*, exodus_file: Path, center, radius: float, properties_file: Path) -> dict:
    """Quality report of the hexes (``mesh_properties.json``) plus the cavity-wall facets; returns a summary."""
    from seisnn.mesh.quality import hex8_quality_report

    points, hexes = read_exodus_hexes(exodus_file)
    corners = points[hexes]
    report = hex8_quality_report(corners)
    edges = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                      (0, 4), (1, 5), (2, 6), (3, 7)])
    lengths = np.linalg.norm(corners[:, edges[:, 0]] - corners[:, edges[:, 1]], axis=-1)
    center = np.asarray(center, dtype=float)
    on_wall = np.abs(np.linalg.norm(points - center, axis=1) - radius) < 1e-3 * radius
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    wall = np.concatenate([hexes[on_wall[hexes][:, list(f)].all(axis=1)][:, list(f)] for f in faces])
    report["cavity_wall"] = {"facets": int(len(wall))}
    if len(wall):
        xyz = points[wall]
        area = 0.5 * np.linalg.norm(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1]), axis=1).sum()
        wall_edges = np.linalg.norm(xyz - np.roll(xyz, -1, axis=1), axis=-1)
        report["cavity_wall"].update(
            edge_median_m=float(np.median(wall_edges)), edge_min_m=float(wall_edges.min()),
            edge_max_m=float(wall_edges.max()),
            area_error_percent=float(100.0 * (area / (4.0 * math.pi * radius**2) - 1.0)))
    report["edges_m"] = {"min": float(lengths.min()), "max": float(lengths.max()),
                         "median_of_element_max": float(np.median(lengths.max(axis=1)))}
    properties_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sj = report["quality"]["cubit_scaled_jacobian"]["statistics"]
    return {
        "hexahedra": int(len(hexes)),
        "min_scaled_jacobian": float(sj["min"]),
        "scaled_jacobian_below_0_5": report["validation"]["scaled_jacobian_below_0_5_count"],
        "non_positive_jacobian": report["validation"]["non_positive_jacobian_count"],
        "min_edge_m": float(lengths.min()),
        "cavity_wall": report["cavity_wall"],
    }
