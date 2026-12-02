"""Salvus mesh HDF5 (``MODEL/*``) access without importing salvus."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def parameter_names(dataset: h5py.Dataset) -> list[str]:
    """Material parameter names from a ``MODEL/data`` ``DIMENSION_LABELS`` attribute."""
    labels = dataset.attrs.get("DIMENSION_LABELS")
    if labels is None or len(labels) < 2:
        raise ValueError("Mesh MODEL/data has no parameter labels")
    label = labels[1]
    if isinstance(label, bytes):
        label = label.decode()
    return [item.strip().upper() for item in str(label).strip("[] ").split("|")]


def read_medium_summary(mesh_file: Path) -> tuple[bool, float | None, float | None, str]:
    """Return homogeneous flag, density, VP, and an explanatory message."""
    if not mesh_file.is_file():
        return False, None, None, f"mesh file is missing: {mesh_file}"
    with h5py.File(mesh_file, "r") as mesh:
        if "MODEL/data" not in mesh:
            return False, None, None, "mesh has no MODEL/data"
        dataset = mesh["MODEL/data"]
        names = parameter_names(dataset)
        if "RHO" not in names:
            return False, None, None, "mesh MODEL/data has no RHO parameter"
        if dataset.ndim not in {2, 3} or dataset.shape[0] == 0:
            return False, None, None, "unsupported or empty MODEL/data layout"
        references = np.asarray(dataset[0, :, ...], dtype=np.float64).reshape(
            len(names), -1
        )[:, 0]
        constant = np.isfinite(references)
        for start in range(0, dataset.shape[0], 16384):
            values = np.asarray(dataset[start : start + 16384], dtype=np.float64)
            values = np.moveaxis(values, 1, 0).reshape(len(names), -1)
            for index, reference in enumerate(references):
                if not constant[index]:
                    continue
                tolerance = max(1.0e-12, 1.0e-11 * abs(reference))
                constant[index] = np.all(np.isfinite(values[index])) and np.allclose(
                    values[index], reference, rtol=1.0e-10, atol=tolerance
                )
        constants = {
            name: float(references[index]) if constant[index] else None
            for index, name in enumerate(names)
        }
        varying = [name for index, name in enumerate(names) if not constant[index]]
    density = constants["RHO"]
    if density is None:
        return (
            False,
            None,
            constants.get("VP"),
            "RHO is spatially varying or contains invalid values",
        )
    if density <= 0.0:
        return False, None, constants.get("VP"), "RHO is non-positive"
    if varying:
        return (
            False,
            density,
            constants.get("VP"),
            "spatially varying mesh parameters: " + ", ".join(varying),
        )
    return True, density, constants.get("VP"), "all mesh parameters are constant"


def block_element_centroids(mesh_file: Path, block: int) -> np.ndarray:
    """Corner centroids (n, 3) of the elements of Exodus element block ``block``.

    The block IDs are the ``element_block_index`` element data that Salvus attaches
    when it reads an Exodus file (``attach_element_block_indices=True``).
    """
    with h5py.File(mesh_file, "r") as mesh:
        if "MODEL/element_data" not in mesh:
            raise ValueError(f"{mesh_file} has no MODEL/element_data (element_block_index)")
        dataset = mesh["MODEL/element_data"]
        names = parameter_names(dataset)
        if "ELEMENT_BLOCK_INDEX" not in names:
            raise ValueError(f"{mesh_file} element data has no element_block_index: {names}")
        index = np.asarray(dataset[:, names.index("ELEMENT_BLOCK_INDEX")], dtype=np.float64)
        selected = np.flatnonzero(np.rint(index) == int(block))
        corners = np.asarray(mesh["MODEL/coordinates"][np.sort(selected)], dtype=np.float64) if selected.size \
            else np.zeros((0, 8, 3))
    return corners.mean(axis=1)
