"""Static bulk and dipole NN kernels per test mass on native GLL points.

The near-field treatment is selected by the keyword arguments:

* **shell** (spherical cavity): ``inner_radius`` given, no ``regularization_radii``;
* **affine** (full and half space): ``inner_radius`` and ``regularization_radii``
  given; adds the local interpolation data used by the affine dipole subtraction;
* **gated** (test mass in a meshed cavity): ``inner_radius=None``; integrates
  all material within ``outer_radius`` and refuses a test mass on a GLL point.
"""

from __future__ import annotations

import numpy as np

from seisnn.constants import GRAVITATIONAL_CONSTANT
from seisnn.nn.geometry import locate_native_point


def integration_kernels(
    *,
    coordinates: np.ndarray,
    volume_weights: np.ndarray,
    density: np.ndarray,
    mass: float,
    locations: np.ndarray,
    directions: np.ndarray,
    outer_radius: float,
    inner_radius: float | None = None,
    regularization_radii: np.ndarray | None = None,
) -> list[dict[str, np.ndarray | float | int]]:
    """Return one kernel dictionary per test mass.

    Keys: ``bulk`` and ``dipole`` (time-independent weights, units of
    G·M·m³/m² and G·M·m³/m³), ``radial_direction``, ``direction_dot_radial``,
    ``selected`` (point count), ``nearest_radius`` [m], ``integrated_volume``
    [m³]; with ``regularization_radii`` also ``offset``, ``regularization_mask``,
    ``regularization_radius``, ``local_element``, ``local_weights``,
    ``local_residual`` and ``local_density``.
    """
    if regularization_radii is not None and inner_radius is None:
        raise ValueError("The affine strategy requires an inner radius")
    kernels = []
    if density.shape != volume_weights.shape:
        raise ValueError("Density and quadrature weights must have matching shapes")
    prefactor = GRAVITATIONAL_CONSTANT * mass
    radii = (
        regularization_radii
        if regularization_radii is not None
        else [None] * len(locations)
    )
    for index, (location, direction, regularization_radius) in enumerate(
        zip(locations, directions, radii, strict=True)
    ):
        local = None
        if regularization_radius is not None:
            local_element, local_weights, local_residual = locate_native_point(
                coordinates, location
            )
            local_density = float(
                np.einsum("p,p->", density[local_element], local_weights)
            )
            if not np.isfinite(local_density) or local_density <= 0.0:
                raise ValueError(f"Test mass {index} has invalid interpolated density")
            local = (local_element, local_weights, local_residual, local_density)
        # Compute the offset from the test mass to each GLL point, the radial
        # distance, and a mask for points within the integration shell/sphere.
        offset = coordinates - location
        radius = np.linalg.norm(offset, axis=-1)
        if inner_radius is None:
            mask = radius <= outer_radius
        else:
            mask = (radius >= inner_radius) & (radius <= outer_radius)
        if regularization_radius is not None:
            regularization_mask = mask & (radius <= regularization_radius)
        selected = int(np.count_nonzero(mask))
        if selected == 0:
            region = "sphere" if inner_radius is None else "shell"
            raise ValueError(f"Test mass {index} has no native points in its {region}")
        if inner_radius is None and float(np.min(radius[mask])) <= 1.0e-6:
            raise ValueError(
                f"Test mass {index} coincides with a GLL point; it must lie in "
                "the cavern void"
            )
        safe_radius = np.where(mask, radius, 1.0)
        radial_direction = offset / safe_radius[..., None]
        direction_dot_radial = np.einsum(
            "epc,c->ep", radial_direction, direction
        )
        common = prefactor * volume_weights * mask
        kernel = {
            "bulk": (
                common
                * density
                * direction_dot_radial
                / safe_radius**2
            ),
            "dipole": common / safe_radius**3,
            "radial_direction": radial_direction,
            "direction_dot_radial": direction_dot_radial,
            "selected": selected,
            "integrated_volume": float(np.sum(volume_weights * mask)),
        }
        if local is None:
            kernel["nearest_radius"] = float(np.min(radius[mask]))
        else:
            local_element, local_weights, local_residual, local_density = local
            kernel.update(
                {
                    "offset": offset,
                    "regularization_mask": regularization_mask,
                    "regularization_radius": float(regularization_radius),
                    "nearest_radius": float(np.min(radius)),
                    "local_element": local_element,
                    "local_weights": local_weights,
                    "local_residual": local_residual,
                    "local_density": local_density,
                }
            )
        kernels.append(kernel)
    return kernels
