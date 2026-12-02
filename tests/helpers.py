"""Test helpers shared across test modules (importable: pytest pythonpath = tests).

Synthetic Salvus-like files only; never copy real data (or meta.json, which
contains a licence token) into the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def require_paths(*paths: Path) -> None:
    """Skip (never fail) a data-dependent test when its inputs are absent."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip("data not available on this machine: " + ", ".join(missing))

# --- synthetic Salvus-like files (no real data is ever copied into the repo) ---

def write_synthetic_volume(path: Path, *, n_times=3, n_elements=2, points=125, storage=128,
                           components=3, drop=None) -> Path:
    """A tiny volume output with Salvus' dataset names and shapes."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as handle:
        handle.attrs["salvus_version"] = np.bytes_(b"2026.5.0")
        if drop != "coordinates_ELASTIC":
            handle.create_dataset("coordinates_ELASTIC", data=rng.random((n_elements, points, 3)))
        if drop != "volume/displacement":
            handle.create_dataset(
                "volume/displacement",
                data=rng.random((n_times, n_elements, components, storage)).astype(np.float32),
            )
    return path


def write_synthetic_mesh(path: Path, *, n_elements=2, rho=(2700.0, 2700.0)) -> Path:
    """A tiny Salvus mesh with MODEL/data labelled [ RHO | VP | VS ] (8 corner values)."""
    data = np.zeros((n_elements, 3, 8))
    for element in range(n_elements):
        data[element, 0, :] = rho[element]
        data[element, 1, :] = 3000.0
        data[element, 2, :] = 1700.0
    with h5py.File(path, "w") as handle:
        handle.create_dataset("MODEL/coordinates", data=np.zeros((n_elements, 8, 3)))
        dataset = handle.create_dataset("MODEL/data", data=data)
        dataset.attrs["DIMENSION_LABELS"] = np.array(
            ["element", "[ RHO | VP | VS ]", "point"], dtype=object
        )
    return path


def write_synthetic_meta(path: Path, *, start=0.0, dt=0.001, steps=20, sources=None) -> Path:
    """A minimal meta.json with the fields SeisNN reads (no licence data)."""
    meta = {
        "forward_run_input": {
            "physics": {"wave_equation": {
                "start_time_in_seconds": start,
                "end_time_in_seconds": 1.0,
                "time_step_in_seconds": dt,
                "point_source": sources or [],
            }},
            "output": {"volume_data": {"sampling_interval_in_time_steps": steps}},
        }
    }
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


# --- structured synthetic spectral-element volume (for NN physics tests) ---

import importlib.util  # noqa: E402
import sys  # noqa: E402


def gll_nodes_1d(order: int = 4) -> np.ndarray:
    from seisnn.nn.gll import gll_nodes_weights_derivative

    return gll_nodes_weights_derivative(order + 1)[0]


def write_structured_volume(directory: Path, *, n: int = 4, h: float = 10.0, center=(0.0, 0.0, 0.0),
                            n_times: int = 5, order: int = 4, seed: int = 0, uniform=None,
                            rho_gradient: float = 0.0) -> dict:
    """n^3 cubic elements of size h centred on ``center``, GLL coordinates in tensor order.

    Writes ``volume.h5`` (float32 displacement, 128 storage points), ``mesh.h5``
    (corner coordinates, RHO/VP/VS on 8 corners, RHO linear in z with
    ``rho_gradient`` [kg m^-4]) and ``meta.json``. ``uniform`` (3-vector) makes
    the displacement spatially uniform, otherwise it is random.
    """
    directory.mkdir(parents=True, exist_ok=True)
    nodes = gll_nodes_1d(order)
    points_1d = order + 1
    center = np.asarray(center, dtype=np.float64)
    lower = center - 0.5 * n * h
    coords = []
    corners = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                origin = lower + h * np.array([i, j, k], dtype=np.float64)
                local = (nodes + 1.0) / 2.0 * h
                grid = np.stack(np.meshgrid(local, local, local, indexing="ij"), axis=-1)
                coords.append((origin + grid).reshape(points_1d**3, 3))
                # Salvus Hex8 tensor order n = i + 2 j + 4 k (x fastest).
                corner_offsets = np.array(
                    [[x, y, z] for z in (0.0, h) for y in (0.0, h) for x in (0.0, h)]
                )
                corners.append(origin + corner_offsets)
    coords = np.asarray(coords)
    corners = np.asarray(corners)
    rng = np.random.default_rng(seed)
    storage = 128
    displacement = np.zeros((n_times, coords.shape[0], 3, storage), dtype=np.float32)
    if uniform is None:
        displacement[..., : points_1d**3] = rng.normal(size=(n_times, coords.shape[0], 3, points_1d**3))
    else:
        displacement[..., : points_1d**3] = np.asarray(uniform, dtype=np.float32)[None, None, :, None]
    with h5py.File(directory / "volume.h5", "w") as handle:
        handle.attrs["salvus_version"] = np.bytes_(b"2026.5.0")
        handle.create_dataset("coordinates_ELASTIC", data=coords)
        handle.create_dataset("volume/displacement", data=displacement)
    data = np.zeros((corners.shape[0], 3, 8))
    data[:, 0, :] = 2700.0 + rho_gradient * corners[:, :, 2]
    data[:, 1, :] = 3000.0
    data[:, 2, :] = 1700.0
    with h5py.File(directory / "mesh.h5", "w") as handle:
        handle.create_dataset("MODEL/coordinates", data=corners)
        dataset = handle.create_dataset("MODEL/data", data=data)
        dataset.attrs["DIMENSION_LABELS"] = np.array(["element", "[ RHO | VP | VS ]", "point"], dtype=object)
    write_synthetic_meta(directory / "meta.json", dt=0.001, steps=20)
    return {
        "volume": directory / "volume.h5",
        "mesh": directory / "mesh.h5",
        "meta": directory / "meta.json",
        "coordinates": coords,
        "corners": corners,
        "center": center,
        "extent": (lower, lower + n * h),
    }


# --- case configurations ---

import shutil  # noqa: E402

HALF_SPACE = REPO_ROOT / "cases" / "benchmarks" / "half_space"


def copy_case(tmp_path: Path, case_dir: Path = None) -> Path:
    """Copy a case folder's configs and scripts into tmp_path (no output/ or figures/)."""
    case_dir = case_dir or HALF_SPACE
    relative = case_dir.relative_to(REPO_ROOT / "cases")
    target = tmp_path / "cases" / relative
    target.mkdir(parents=True)
    for pattern in ("config*.yaml", "*.py", "*.sh"):
        for path in case_dir.glob(pattern):
            shutil.copy(path, target / path.name)
    return target


def require_salvus() -> None:
    """Skip a test that needs Salvus (licence + local site) when it is not importable."""
    try:
        import salvus.namespace  # noqa: F401
    except Exception as error:  # ImportError or a licence failure
        pytest.skip(f"Salvus not available: {error}")


# --- structured box of order-4 elements with a prescribed displacement field (vector NN tests) ---


def box_elements(lower, upper, h: float, order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """GLL coordinates (E, (order+1)^3, 3) and tensor-ordered corners (E, 8, 3) of a cubic grid."""
    nodes = gll_nodes_1d(order)
    lower = np.asarray(lower, dtype=np.float64)
    counts = np.rint((np.asarray(upper, dtype=np.float64) - lower) / h).astype(int)
    local = (nodes + 1.0) / 2.0 * h
    grid = np.stack(np.meshgrid(local, local, local, indexing="ij"), axis=-1).reshape(-1, 3)
    corner_offsets = np.array([[x, y, z] for z in (0.0, h) for y in (0.0, h) for x in (0.0, h)])
    origins = lower + h * np.stack(
        np.meshgrid(*(np.arange(c) for c in counts), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    return origins[:, None, :] + grid[None], origins[:, None, :] + corner_offsets[None]


def write_box_files(directory: Path, coordinates: np.ndarray, corners: np.ndarray, field, n_times: int = 3,
                    rho: float = 2700.0) -> dict:
    """``volume.h5`` / ``mesh.h5`` / ``meta.json`` with displacement ``field(coordinates, t) -> (E, P, 3)``."""
    directory.mkdir(parents=True, exist_ok=True)
    points = coordinates.shape[1]
    displacement = np.zeros((n_times, coordinates.shape[0], 3, 128), dtype=np.float32)
    for t in range(n_times):
        displacement[t, :, :, :points] = np.transpose(field(coordinates, t), (0, 2, 1))
    with h5py.File(directory / "volume.h5", "w") as handle:
        handle.attrs["salvus_version"] = np.bytes_(b"2026.5.0")
        handle.create_dataset("coordinates_ELASTIC", data=coordinates)
        handle.create_dataset("volume/displacement", data=displacement)
    data = np.zeros((corners.shape[0], 3, 8))
    data[:, 0, :] = rho
    data[:, 1, :] = 3000.0
    data[:, 2, :] = 1700.0
    with h5py.File(directory / "mesh.h5", "w") as handle:
        handle.create_dataset("MODEL/coordinates", data=corners)
        dataset = handle.create_dataset("MODEL/data", data=data)
        dataset.attrs["DIMENSION_LABELS"] = np.array(["element", "[ RHO | VP | VS ]", "point"], dtype=object)
    write_synthetic_meta(directory / "meta.json", dt=0.001, steps=20)
    return {"volume_file": directory / "volume.h5", "mesh_file": directory / "mesh.h5",
            "metadata_file": directory / "meta.json"}


def run_vector_nn(*, volume_file, mesh_file, metadata_file, **options):
    """The vector engine (seisnn.nn.vector.vector_forces) on files, for the engine-level tests."""
    import seisnn
    from seisnn.nn.vector import vector_forces

    with seisnn.open_volume(volume_file, mesh_file, metadata_file) as vol:
        return vector_forces(vol, **options)


def load_script(path: Path, name: str = "case_script"):
    """Import a case script (e.g. ``cases/benchmarks/half_space/02_simulate.py``) as a module."""
    folder = str(Path(path).parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
