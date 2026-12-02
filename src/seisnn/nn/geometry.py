"""Native GLL geometry of spectral elements: coordinate map, Jacobians, quadrature
weights and point location.
"""

from __future__ import annotations

import numpy as np

from seisnn.nn.gll import (
    barycentric_weights,
    gll_nodes_weights_derivative,
    lagrange_basis_and_derivative,
)

def evaluate_coordinate_map(
    element_coordinates: np.ndarray,
    reference_point: np.ndarray,
    nodes: np.ndarray,
    barycentric: np.ndarray,
    nodal_derivative: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Evaluate the physical coordinates and 
    Jacobian of a spectral element at a reference point."""
    bases = []
    derivatives = []
    for coordinate in reference_point:
        basis, derivative = lagrange_basis_and_derivative(
            coordinate, nodes, barycentric, nodal_derivative
        )
        bases.append(basis)
        derivatives.append(derivative)
    # Physical position 
    position = np.einsum("i,j,k,ijkc->c", *bases, element_coordinates)
    # Jacobian matrices for the coordinate transformation from reference to physical space
    jacobian = np.column_stack(
        (
            np.einsum(
                "i,j,k,ijkc->c",
                derivatives[0],
                bases[1],
                bases[2],
                element_coordinates,
            ),
            np.einsum(
                "i,j,k,ijkc->c",
                bases[0],
                derivatives[1],
                bases[2],
                element_coordinates,
            ),
            np.einsum(
                "i,j,k,ijkc->c",
                bases[0],
                bases[1],
                derivatives[2],
                element_coordinates,
            ),
        )
    )
    return position, jacobian, bases


def locate_native_point(
    coordinates: np.ndarray, point: np.ndarray
) -> tuple[int, np.ndarray, float]:
    """Locate a physical point in the spectral-element mesh and return
    its element index, element-local GLL interpolation weights, and
    physical-coordinate residual.
    """
    # Infer the number of GLL points per dimension
    points_per_element = int(coordinates.shape[1])
    points_1d = int(round(points_per_element ** (1.0 / 3.0)))
    if points_1d**3 != points_per_element:
        raise ValueError("Native coordinates are not a tensor-product element")

    # Construct the reference GLL system
    nodes, _, nodal_derivative = gll_nodes_weights_derivative(points_1d)
    barycentric = barycentric_weights(nodes)
    # Restore the tensor-product structure
    tensor_coordinates = coordinates.reshape(
        coordinates.shape[0], points_1d, points_1d, points_1d, 3
    )
    # Find candidate elements using bounding boxes with tolerance
    scale = float(np.max(np.ptp(coordinates, axis=(0, 1))))
    tolerance = max(1.0e-8, 1.0e-10 * scale)
    lower = np.min(coordinates, axis=1) - tolerance
    upper = np.max(coordinates, axis=1) + tolerance
    candidates = np.flatnonzero(
        np.all((point >= lower) & (point <= upper), axis=1)
    )
    if candidates.size == 0:
        raise ValueError(f"No output element bounds contain {point.tolist()}")

    # Invert the coordinate map for each candidate element to find the reference coordinates and interpolation weights
    solutions = []
    for element in candidates:
        reference = np.zeros(3, dtype=np.float64)
        residual_norm = np.inf
        bases = None
        for _ in range(30):
            position, jacobian, bases = evaluate_coordinate_map(
                tensor_coordinates[element],
                reference,
                nodes,
                barycentric,
                nodal_derivative,
            )
            residual = position - point
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm <= tolerance:
                break
            try:
                # Newton iteration
                reference -= np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError:
                break
        if (
            bases is not None
            and residual_norm <= tolerance
            and np.all(np.abs(reference) <= 1.0 + 1.0e-8)
        ):
            # Construct the interpolation weights
            weights = np.einsum("i,j,k->ijk", *bases).ravel()
            solutions.append((int(element), weights, residual_norm))
    if not solutions:
        raise ValueError(f"Could not locate test mass at {point.tolist()}")
    element, weights, residual = min(solutions, key=lambda item: item[2])
    if not np.isclose(np.sum(weights), 1.0, atol=1.0e-10):
        raise ValueError("Local interpolation weights do not sum to one")
    return element, weights, residual


def native_gll_geometry(
    coordinates: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Return native dV, shape order, derivative matrix, and inverse Jacobian."""
    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError("Native coordinates must have shape (element, point, 3)")
    points_per_element = int(coordinates.shape[1])
    points_1d = int(round(points_per_element ** (1.0 / 3.0)))
    if points_1d**3 != points_per_element:
        raise ValueError(
            f"Expected a tensor-product point count, got {points_per_element}"
        )
    _, weights_1d, derivative = gll_nodes_weights_derivative(points_1d)
    # Get the GLL quadrature weights and derivative matrix
    coordinate_tensor = coordinates.reshape(
        coordinates.shape[0], points_1d, points_1d, points_1d, 3
    )
    derivative_0 = np.einsum(
        "ip,epjkc->eijkc", derivative, coordinate_tensor
    )
    derivative_1 = np.einsum(
        "jp,eipkc->eijkc", derivative, coordinate_tensor
    )
    derivative_2 = np.einsum(
        "kp,eijpc->eijkc", derivative, coordinate_tensor
    )
    jacobian = np.stack(
        (derivative_0, derivative_1, derivative_2), axis=-1
    )
    determinant = np.linalg.det(jacobian)
    if not np.all(np.isfinite(determinant)) or np.any(determinant == 0.0):
        raise ValueError("The native coordinate map has an invalid Jacobian")
    signs = np.sign(determinant)
    if not (np.all(signs > 0.0) or np.all(signs < 0.0)):
        raise ValueError("The native coordinate map contains folded elements")
    tensor_weights = np.einsum(
        "i,j,k->ijk", weights_1d, weights_1d, weights_1d
    )
    volume_weights = (
        np.abs(determinant) * tensor_weights[None, ...]
    ).reshape(coordinates.shape[:2])
    inverse_jacobian = np.linalg.inv(jacobian).reshape(
        coordinates.shape[0], points_per_element, 3, 3
    )
    if not np.all(np.isfinite(inverse_jacobian)):
        raise ValueError("The native coordinate map has an invalid inverse Jacobian")
    return volume_weights, points_1d - 1, derivative, inverse_jacobian


def volume_element_corners(coordinates: np.ndarray) -> np.ndarray:
    points_per_element = int(coordinates.shape[1])
    points_1d = int(round(points_per_element ** (1.0 / 3.0)))
    if points_1d**3 != points_per_element:
        raise ValueError("Volume coordinates are not tensor-product elements")
    tensor = coordinates.reshape(
        coordinates.shape[0], points_1d, points_1d, points_1d, 3
    )
    return tensor[:, [0, -1]][:, :, [0, -1]][:, :, :, [0, -1]].reshape(
        coordinates.shape[0], 8, 3
    )
