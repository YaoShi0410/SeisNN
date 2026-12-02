"""Refined quadrature on spectral elements and their faces, as effective nodal weights.

The NN integrands are linear in the displacement, so a refined rule on an
element (or face) reduces to weights on its GLL nodes: the displacement at a
refined point is the Lagrange interpolant of the nodal values. Near a test
mass this replaces the order-4 GLL rule, which is inaccurate for the 1/r^2
and 1/r^3 kernels a few metres away.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss

from seisnn.nn.gll import barycentric_weights, gll_nodes_weights_derivative


def subdivided_gauss_1d(subdivisions: int, points_per_cell: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """1-D Gauss-Legendre rule on ``subdivisions`` equal cells of [-1, 1]."""
    nodes, weights = leggauss(points_per_cell)
    edges = np.linspace(-1.0, 1.0, subdivisions + 1)
    half = 0.5 * (edges[1] - edges[0])
    points = np.concatenate([edges[i] + (nodes + 1.0) * half for i in range(subdivisions)])
    return points, np.tile(weights * half, subdivisions)


def lagrange_matrices(points: np.ndarray, number_of_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """``(L, D)`` (n_points, n_nodes): GLL Lagrange basis and its derivative at ``points``."""
    nodes, _, _ = gll_nodes_weights_derivative(number_of_nodes)
    bary = barycentric_weights(nodes)
    basis = np.empty((points.size, number_of_nodes))
    derivative = np.empty_like(basis)
    for row, point in enumerate(points):
        difference = point - nodes
        match = np.flatnonzero(np.isclose(difference, 0.0, atol=1.0e-13))
        if match.size:
            raise ValueError("refined quadrature points must not coincide with GLL nodes")
        temporary = bary / difference
        basis[row] = temporary / np.sum(temporary)
        derivative[row] = basis[row] * (np.sum(basis[row] / difference) - 1.0 / difference)
    return basis, derivative


def refined_volume_rule(element_coordinates: np.ndarray, subdivisions: int):
    """Refined points (E, Q, Q, Q, 3), weights |J| w (E, Q, Q, Q) and 1-D basis L (Q, n).

    ``element_coordinates`` are tensor-ordered GLL coordinates (E, n, n, n, 3).
    """
    n = element_coordinates.shape[1]
    points_1d, weights_1d = subdivided_gauss_1d(subdivisions)
    basis, derivative = lagrange_matrices(points_1d, n)
    x = element_coordinates
    position = np.einsum("ia,jb,kc,eabcd->eijkd", basis, basis, basis, x, optimize=True)
    jacobian = np.stack(
        [
            np.einsum("ia,jb,kc,eabcd->eijkd", derivative, basis, basis, x, optimize=True),
            np.einsum("ia,jb,kc,eabcd->eijkd", basis, derivative, basis, x, optimize=True),
            np.einsum("ia,jb,kc,eabcd->eijkd", basis, basis, derivative, x, optimize=True),
        ],
        axis=-1,
    )
    determinant = np.abs(np.linalg.det(jacobian))
    weights = determinant * np.einsum("i,j,k->ijk", weights_1d, weights_1d, weights_1d)[None]
    return position, weights, basis


def project_to_nodes(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Effective nodal weights: sum_q values(q) L_a(q1) L_b(q2) L_c(q3).

    ``values`` (E, Q, Q, Q, ...) -> (E, n, n, n, ...).
    """
    return np.einsum("eijk...,ia,jb,kc->eabc...", values, basis, basis, basis, optimize=True)


def face_geometry(face_coordinates: np.ndarray, element_centroids: np.ndarray):
    """GLL area weights (F, n, n) and unit normals (F, n, n, 3) of faces (F, n, n, 3).

    Normals point away from the owning element's centroid (outward from it).
    """
    n = face_coordinates.shape[1]
    _, weights_1d, derivative = gll_nodes_weights_derivative(n)
    d_s = np.einsum("ia,fajd->fijd", derivative, face_coordinates)
    d_t = np.einsum("ja,fiad->fijd", derivative, face_coordinates)
    cross = np.cross(d_s, d_t)
    area = np.linalg.norm(cross, axis=-1)
    normal = cross / area[..., None]
    outward = np.einsum("fijd,fd->fij", normal, face_coordinates.mean(axis=(1, 2)) - element_centroids)
    normal = normal * np.sign(outward)[..., None]
    return area * np.outer(weights_1d, weights_1d)[None], normal


def refined_face_rule(face_coordinates: np.ndarray, element_centroids: np.ndarray, subdivisions: int):
    """Refined face points (F, Q, Q, 3), area weights (F, Q, Q), normals (F, Q, Q, 3), basis (Q, n)."""
    n = face_coordinates.shape[1]
    points_1d, weights_1d = subdivided_gauss_1d(subdivisions)
    basis, derivative = lagrange_matrices(points_1d, n)
    position = np.einsum("ia,jb,fabd->fijd", basis, basis, face_coordinates)
    d_s = np.einsum("ia,jb,fabd->fijd", derivative, basis, face_coordinates)
    d_t = np.einsum("ia,jb,fabd->fijd", basis, derivative, face_coordinates)
    cross = np.cross(d_s, d_t)
    area = np.linalg.norm(cross, axis=-1)
    normal = cross / area[..., None]
    outward = np.einsum("fijd,fd->fij", normal, face_coordinates.mean(axis=(1, 2)) - element_centroids)
    normal = normal * np.sign(outward)[..., None]
    return position, area * np.outer(weights_1d, weights_1d)[None], normal, basis
