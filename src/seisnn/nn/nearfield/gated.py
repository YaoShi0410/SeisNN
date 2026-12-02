"""Gated strategy: integrate all material around a test mass in a cavern void, behind a
mesh-only near-field quadrature gate.

The gate compares the order-4 GLL rule with a subdivided Gauss rule on every
element near the test mass for constant test fields, and checks that the test
mass is in the void.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial.legendre import leggauss

from seisnn.geometry.locate import _TENSOR_CORNERS, locate_point
from seisnn.nn.gll import gll_nodes_weights_derivative

SIMULATION_ORDER = 4


def trilinear_points_and_weights(
    corners: np.ndarray, reference: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map reference points through each Hex8 and return points and |J| w."""
    factors = 1.0 + _TENSOR_CORNERS[None, :, :] * reference[:, None, :]
    shape = np.prod(factors, axis=2) / 8.0
    derivative = np.empty(reference.shape[:1] + (8, 3))
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        derivative[:, :, axis] = (
            _TENSOR_CORNERS[None, :, axis]
            * factors[:, :, others[0]]
            * factors[:, :, others[1]]
            / 8.0
        )
    points = np.einsum("qn,enc->eqc", shape, corners)
    jacobian = np.einsum("qna,enc->eqca", derivative, corners)
    determinant = np.linalg.det(jacobian)
    if np.any(determinant <= 0.0):
        raise ValueError("Non-positive Jacobian in a near-field element")
    return points, determinant * weights[None, :]


def tensor_rule(nodes: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(
        [[a, b, c] for c in nodes for b in nodes for a in nodes], dtype=np.float64
    )
    tensor_weights = np.asarray(
        [wa * wb * wc for wc in weights for wb in weights for wa in weights]
    )
    return points, tensor_weights


def subdivided_gauss_rule(subdivisions: int, points_1d: int = 4):
    """Gauss-Legendre rule on subdivisions^3 sub-cells of the reference cube."""
    nodes, weights = leggauss(points_1d)
    cell_points, cell_weights = tensor_rule(nodes, weights)
    edges = np.linspace(-1.0, 1.0, subdivisions + 1)
    half = 1.0 / subdivisions
    points, all_weights = [], []
    for a in edges[:-1]:
        for b in edges[:-1]:
            for c in edges[:-1]:
                lower = np.asarray([a, b, c])
                points.append(lower + (cell_points + 1.0) * half)
                all_weights.append(cell_weights * half**3)
    return np.vstack(points), np.concatenate(all_weights)


def kernel_test_integrals(
    *, points: np.ndarray, weights: np.ndarray, density: float,
    location: np.ndarray, direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-element static NN kernel integrals (bulk; dipole for uniform u=e_j)."""
    offset = points - location
    radius = np.linalg.norm(offset, axis=-1)
    radial = offset / radius[..., None]
    direction_dot_radial = radial @ direction
    bulk = np.sum(weights * density * direction_dot_radial / radius**2, axis=1)
    dipole = np.sum(
        (weights * density / radius**3)[..., None]
        * (direction[None, None, :] - 3.0 * radial * direction_dot_radial[..., None]),
        axis=1,
    )
    return bulk, dipole


def near_field_check(
    *, mesh_file: Path, locations: np.ndarray, directions: np.ndarray,
    density: float, radius_limit: float = 10.0, subdivisions: int = 4,
    tolerance: float = 0.01, order: int = SIMULATION_ORDER,
) -> dict:
    """Mesh-only gates: test mass in the void, GLL accuracy near the test mass.

    The NN kernels vary as 1/r^2 and 1/r^3 and the nearest rock is only a
    few metres from the test mass. The order-4 GLL rule used for the
    wavefield integration is compared with a subdivided Gauss rule on every
    element within near_field.radius_m, for constant test fields.
    """
    radius_limit = float(radius_limit)
    subdivisions = int(subdivisions)
    tolerance = float(tolerance)
    density = float(density)
    # Read the tensor-ordered element corners with h5py; importing Salvus
    # would need a licence server, which compute nodes may not reach.
    with h5py.File(mesh_file, "r") as mesh:
        corners = np.asarray(mesh["MODEL/coordinates"], dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1:] != (8, 3):
        raise ValueError(
            f"Expected first-order hex corners in MODEL/coordinates, got {corners.shape}"
        )
    centroids = corners.mean(axis=1)

    gll_nodes, gll_weights, _ = gll_nodes_weights_derivative(order + 1)
    rules = {
        "gll": tensor_rule(gll_nodes, gll_weights),
        "refined": subdivided_gauss_rule(subdivisions),
        "refined_x2": subdivided_gauss_rule(2 * subdivisions),
    }
    report = {"radius_m": radius_limit, "tolerance": tolerance, "test_masses": []}
    for index, (location, direction) in enumerate(zip(locations, directions)):
        located = locate_point(corners, location)
        near = np.flatnonzero(
            np.linalg.norm(centroids - location, axis=1) <= radius_limit
        )
        if near.size == 0:
            raise ValueError(f"No elements within {radius_limit} m of test mass {index}")
        results = {}
        nearest = np.inf
        for name, (reference, weights) in rules.items():
            points, scaled = trilinear_points_and_weights(
                corners[near], reference, weights
            )
            nearest = min(nearest, float(np.min(np.linalg.norm(points - location, axis=-1))))
            results[name] = kernel_test_integrals(
                points=points, weights=scaled, density=density,
                location=location, direction=direction,
            )

        def errors(name: str) -> dict:
            bulk, dipole = results[name]
            ref_bulk, ref_dipole = results["refined_x2"]
            # Element-wise absolute sums avoid cancellation in the norm.
            return {
                "bulk": float(np.sum(np.abs(bulk - ref_bulk)) / np.sum(np.abs(ref_bulk))),
                "dipole": float(
                    np.sum(np.abs(dipole - ref_dipole)) / np.sum(np.abs(ref_dipole))
                ),
            }

        entry = {
            "location_m": location.tolist(),
            "in_void": located is None,
            "near_elements": int(near.size),
            "nearest_material_point_m": nearest,
            "gll_error": errors("gll"),
            "refined_error": errors("refined"),
        }
        entry["passed"] = bool(
            entry["in_void"]
            and max(entry["gll_error"].values()) <= tolerance
            and max(entry["refined_error"].values()) <= 0.1 * tolerance
        )
        report["test_masses"].append(entry)
        print(
            f"Test mass {index} {location.tolist()}: in void={entry['in_void']}, "
            f"{near.size} elements within {radius_limit:g} m, nearest material "
            f"point {nearest:.3f} m; order-{order} GLL vs "
            f"{2 * subdivisions}^3-subdivided Gauss: bulk "
            f"{entry['gll_error']['bulk']:.2e}, dipole {entry['gll_error']['dipole']:.2e} "
            f"(tolerance {tolerance:g}); refined-rule convergence "
            f"{max(entry['refined_error'].values()):.1e}",
            flush=True,
        )
    report["passed"] = all(entry["passed"] for entry in report["test_masses"])
    return report
