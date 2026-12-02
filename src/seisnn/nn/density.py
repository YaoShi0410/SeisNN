"""Mesh density (RHO) sampled on the volume-output GLL points.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from seisnn.io.salvus_mesh import parameter_names
from seisnn.nn.geometry import volume_element_corners
from seisnn.nn.gll import gll_nodes_weights_derivative

def map_volume_to_mesh_elements(
    *, mesh_coordinates: np.ndarray, volume_coordinates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Match an ROI volume output to its parent mesh elements geometrically."""
    if mesh_coordinates.ndim != 3 or mesh_coordinates.shape[-1] != 3:
        raise ValueError("Mesh coordinates must have shape (element, point, 3)")
    if mesh_coordinates.shape[1] != 8:
        raise ValueError(
            "Density interpolation currently requires eight mesh corners per element"
        )
    volume_corners = volume_element_corners(volume_coordinates)
    mesh_centroids = np.mean(mesh_coordinates, axis=1)
    volume_centroids = np.mean(volume_corners, axis=1)
    distances, element_indices = cKDTree(mesh_centroids).query(volume_centroids)
    element_indices = np.asarray(element_indices, dtype=np.int64)
    if np.unique(element_indices).size != element_indices.size:
        raise ValueError("Volume elements do not map uniquely to mesh elements")

    matched_coordinates = mesh_coordinates[element_indices]
    element_scale = np.max(np.ptp(matched_coordinates, axis=1), axis=1)
    tolerance = np.maximum(1.0e-8, 1.0e-8 * element_scale)
    if np.any(distances > tolerance):
        worst = int(np.argmax(distances / tolerance))
        raise ValueError(
            "Could not match volume element "
            f"{worst} to the mesh: centroid residual={distances[worst]:.3e} m"
        )

    corner_distances = np.linalg.norm(
        volume_corners[:, :, None, :] - matched_coordinates[:, None, :, :],
        axis=-1,
    )
    corner_indices = np.argmin(corner_distances, axis=2)
    corner_residuals = np.take_along_axis(
        corner_distances, corner_indices[:, :, None], axis=2
    )[:, :, 0]
    if np.any(corner_residuals > tolerance[:, None]):
        raise ValueError("Volume-element corners do not match the parent mesh")
    if any(np.unique(row).size != 8 for row in corner_indices):
        raise ValueError("Volume-element corners do not map uniquely")
    return element_indices, corner_indices


def interpolate_corner_field_to_gll(
    corner_values: np.ndarray,
    corner_indices: np.ndarray,
    points_per_element: int,
) -> np.ndarray:
    """Interpolate an element-wise eight-corner field to native GLL points."""
    points_1d = int(round(points_per_element ** (1.0 / 3.0)))
    if points_1d**3 != points_per_element:
        raise ValueError("Volume coordinates are not tensor-product elements")
    nodes, _, _ = gll_nodes_weights_derivative(points_1d)
    linear_basis = np.column_stack(((1.0 - nodes) / 2.0, (1.0 + nodes) / 2.0))
    ordered_corners = np.take_along_axis(corner_values, corner_indices, axis=1)
    corner_tensor = ordered_corners.reshape(-1, 2, 2, 2)
    return np.einsum(
        "ia,jb,kc,eabc->eijk",
        linear_basis,
        linear_basis,
        linear_basis,
        corner_tensor,
    ).reshape(corner_values.shape[0], points_per_element)


def read_density_field(
    *, mesh_file: Path, volume_coordinates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Read RHO from a Salvus mesh and sample it on volume-output GLL points."""
    with h5py.File(mesh_file, "r") as mesh:
        required = ("MODEL/data", "MODEL/coordinates")
        missing = [name for name in required if name not in mesh]
        if missing:
            raise ValueError(f"{mesh_file} is missing: " + ", ".join(missing))
        dataset = mesh["MODEL/data"]
        parameters = parameter_names(dataset)
        if "RHO" not in parameters:
            raise ValueError(f"Mesh material fields do not contain RHO: {parameters}")
        mesh_coordinates = np.asarray(mesh["MODEL/coordinates"], dtype=np.float64)
        if dataset.ndim == 2:
            mesh_density = np.asarray(
                dataset[:, parameters.index("RHO")], dtype=np.float64
            )[:, None]
        elif dataset.ndim == 3:
            mesh_density = np.asarray(
                dataset[:, parameters.index("RHO"), :], dtype=np.float64
            )
        else:
            raise ValueError("Unsupported MODEL/data layout")

    element_indices, corner_indices = map_volume_to_mesh_elements(
        mesh_coordinates=mesh_coordinates,
        volume_coordinates=volume_coordinates,
    )
    selected_density = mesh_density[element_indices]
    points_per_element = volume_coordinates.shape[1]
    if selected_density.shape[1] == 1:
        density = np.broadcast_to(
            selected_density, (selected_density.shape[0], points_per_element)
        ).copy()
    elif selected_density.shape[1] == 8:
        density = interpolate_corner_field_to_gll(
            selected_density, corner_indices, points_per_element
        )
    elif selected_density.shape[1] == points_per_element:
        density = selected_density.copy()
    else:
        raise ValueError(
            "RHO must be element-wise, eight-corner, or native-GLL data; got "
            f"{selected_density.shape[1]} values per element"
        )
    if density.size == 0 or not np.all(np.isfinite(density)):
        raise ValueError("Mesh RHO field is empty or contains non-finite values")
    if np.any(density <= 0.0):
        raise ValueError("Mesh RHO field must be positive")
    return density, element_indices
