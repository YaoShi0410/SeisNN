"""Displacement gradient on native GLL points.
"""

from __future__ import annotations

import numpy as np

def displacement_gradient_from_gll(
    *,
    displacement: np.ndarray,
    derivative: np.ndarray,
    inverse_jacobian: np.ndarray,
) -> np.ndarray:
    """Differentiate native GLL displacement into physical coordinates."""
    if displacement.ndim != 4 or displacement.shape[2] != 3:
        raise ValueError("Displacement must have shape (time, element, 3, point)")
    points_per_element = int(displacement.shape[3])
    points_1d = int(round(points_per_element ** (1.0 / 3.0)))
    if points_1d**3 != points_per_element:
        raise ValueError("Displacement points are not a tensor-product element")
    if derivative.shape != (points_1d, points_1d):
        raise ValueError("GLL derivative matrix does not match displacement")
    if inverse_jacobian.shape != (
        displacement.shape[1],
        points_per_element,
        3,
        3,
    ):
        raise ValueError("Inverse Jacobian does not match displacement geometry")

    displacement_tensor = displacement.reshape(
        displacement.shape[0],
        displacement.shape[1],
        3,
        points_1d,
        points_1d,
        points_1d,
    )
    reference_gradient = np.stack(
        (
            np.einsum(
                "aq,teiqbc->teiabc", derivative, displacement_tensor
            ),
            np.einsum(
                "bq,teiaqc->teiabc", derivative, displacement_tensor
            ),
            np.einsum(
                "cq,teiabq->teiabc", derivative, displacement_tensor
            ),
        ),
        axis=-1,
    )
    inverse_tensor = inverse_jacobian.reshape(
        inverse_jacobian.shape[0],
        points_1d,
        points_1d,
        points_1d,
        3,
        3,
    )
    physical_gradient = np.einsum(
        "teiabcq,eabcqj->teijabc",
        reference_gradient,
        inverse_tensor,
        optimize=True,
    )
    del reference_gradient
    physical_gradient = physical_gradient.reshape(
        displacement.shape[0],
        displacement.shape[1],
        9,
        points_per_element,
    )
    if not np.all(np.isfinite(physical_gradient)):
        raise ValueError("Calculated displacement gradient contains non-finite values")
    return physical_gradient
