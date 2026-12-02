"""Affine-regularized dipole kernel: choice of the complete local subtraction spheres.

Each test mass gets the largest complete sphere that fits inside the physical
domain and the volume-output region, times a safety factor; inside it the local
affine field is subtracted from the dipole kernel.
"""

from __future__ import annotations

import numpy as np

from seisnn.nn.geometry import volume_element_corners


def dipole_regularization_radii(
    *,
    coordinates: np.ndarray,
    locations: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    domain_bounds: tuple[np.ndarray, np.ndarray] | None,
    roi: tuple[np.ndarray, float] | None,
    requested: float | str | list | None = None,
    safety_factor: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose complete local spheres on which affine subtraction is safe.

    Returns ``(radii, maximum_radii)`` [m] per test mass. ``domain_bounds`` is
    ``(lower, upper)`` of the physical box; ``roi`` is ``(center, radius)`` of the
    volume-output region of interest when output is restricted to it.
    """
    safety_factor = float(safety_factor)
    if not np.isfinite(safety_factor) or not 0.0 < safety_factor <= 1.0:
        raise ValueError(
            "regularization_safety_factor must be finite and in (0, 1]"
        )

    maximum_radii = np.full(locations.shape[0], outer_radius, dtype=np.float64)
    if domain_bounds is not None:
        lower = np.asarray(domain_bounds[0], dtype=np.float64)
        upper = np.asarray(domain_bounds[1], dtype=np.float64)
        physical_clearance = np.minimum(
            locations - lower[None, :], upper[None, :] - locations
        ).min(axis=1)
        maximum_radii = np.minimum(maximum_radii, physical_clearance)

    if roi is not None:
        roi_center = np.asarray(roi[0], dtype=np.float64)
        roi_radius = float(roi[1])
        corners = volume_element_corners(coordinates)
        element_centers = np.mean(corners, axis=1)
        element_radius = float(
            np.max(np.linalg.norm(corners - element_centers[:, None, :], axis=2))
        )
        roi_clearance = (
            roi_radius
            - np.linalg.norm(locations - roi_center[None, :], axis=1)
            - element_radius
        )
        maximum_radii = np.minimum(maximum_radii, roi_clearance)

    if requested is None or (
        isinstance(requested, str) and requested.strip().lower() == "auto"
    ):
        radii = safety_factor * maximum_radii
    else:
        values = np.asarray(requested, dtype=np.float64)
        if values.ndim == 0:
            radii = np.full(locations.shape[0], float(values), dtype=np.float64)
        elif values.shape == (locations.shape[0],):
            radii = values
        else:
            raise ValueError(
                "regularization_radius_m must be auto, a scalar, or one value "
                "per test mass"
            )

    if not np.all(np.isfinite(maximum_radii)) or np.any(
        maximum_radii <= inner_radius
    ):
        raise ValueError(
            "No complete spherical neighborhood larger than the cavity is "
            "available for dipole regularization; enlarge/recenter the volume ROI"
        )
    if not np.all(np.isfinite(radii)) or np.any(radii <= inner_radius):
        raise ValueError(
            "Every dipole regularization radius must exceed inner_radius_m"
        )
    if np.any(radii > maximum_radii * (1.0 + 1.0e-12)):
        raise ValueError(
            "A requested dipole regularization radius crosses a physical or "
            "volume-output boundary"
        )
    return radii, maximum_radii
