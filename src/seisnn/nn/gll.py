"""Legendre-Gauss-Lobatto nodes, weights, derivative matrix and barycentric Lagrange basis.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import Legendre

def gll_nodes_weights_derivative(
    number_of_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Legendre-Gauss-Lobatto nodes, weights, and derivative matrix."""
    if number_of_points < 2:
        raise ValueError("At least two GLL points are required per dimension")
    degree = number_of_points - 1
    # Construct the Legendre polynomial of the given degree and find its roots for the GLL nodes.
    polynomial = Legendre.basis(degree)
    # The GLL nodes include the endpoints -1 and 1, and the roots of the derivative of the Legendre polynomial.
    roots = np.asarray(polynomial.deriv().roots())
    # NumPy >= 2.5 may return the (real) roots as complex numbers.
    if np.iscomplexobj(roots):
        if np.max(np.abs(roots.imag), initial=0.0) > 1.0e-12:
            raise ValueError("Legendre derivative has non-real roots")
        roots = roots.real
    nodes = np.concatenate(([-1.0], roots, [1.0]))
    # GLL quadrature weights
    weights = 2.0 / (
        degree * (degree + 1) * np.asarray(polynomial(nodes)) ** 2
    )
    # barycentric interpolation weight.
    barycentric = np.asarray(
        [
            1.0 / np.prod(nodes[index] - np.delete(nodes, index))
            for index in range(number_of_points)
        ]
    )
    # derivative matrix
    derivative = np.zeros((number_of_points, number_of_points))
    for row in range(number_of_points):
        for column in range(number_of_points):
            if row != column:
                derivative[row, column] = (
                    barycentric[column]
                    / barycentric[row]
                    / (nodes[row] - nodes[column])
                )
        derivative[row, row] = -np.sum(derivative[row])
    return nodes, weights, derivative


def barycentric_weights(nodes: np.ndarray) -> np.ndarray:
    """Return barycentric interpolation weights for the given nodes."""
    return np.asarray(
        [
            1.0 / np.prod(nodes[index] - np.delete(nodes, index))
            for index in range(nodes.size)
        ]
    )


def lagrange_basis_and_derivative(
    coordinate: float,
    nodes: np.ndarray,
    barycentric: np.ndarray,
    nodal_derivative: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """ Evaluate the Lagrange basis functions and their derivatives at a given coordinate."""
    # Distance from the requested point to every GLL node
    difference = coordinate - nodes
    # Check whether the coordinate is exactly a GLL node
    matching = np.flatnonzero(np.isclose(difference, 0.0, atol=1.0e-13))
    if matching.size:
        basis = np.zeros(nodes.size, dtype=np.float64)
        basis[matching[0]] = 1.0
        return basis, nodal_derivative[matching[0]]
    # barycentric Lagrange formula
    temporary = barycentric / difference
    basis = temporary / np.sum(temporary)
    # Derivative of the Lagrange basis
    derivative = basis * (
        np.sum(basis / difference) - 1.0 / difference
    )
    return basis, derivative
