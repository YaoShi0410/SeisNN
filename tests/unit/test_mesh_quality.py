#!/usr/bin/env python3
"""Analytic tests of the Hex8 quality calculations."""

import unittest

import numpy as np

from seisnn.mesh.quality import calculate_hex8_metrics


def unit_cube() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )


class Hex8QualityTests(unittest.TestCase):
    def test_unit_cube(self) -> None:
        metrics = calculate_hex8_metrics(unit_cube()[None, :, :])
        self.assertAlmostEqual(metrics["cubit_jacobian_m3"][0], 1.0)
        self.assertAlmostEqual(metrics["cubit_scaled_jacobian"][0], 1.0)
        self.assertAlmostEqual(metrics["specfem3d_skewness"][0], 0.0)
        self.assertAlmostEqual(metrics["element_volume_m3"][0], 1.0)
        self.assertAlmostEqual(metrics["edge_aspect_ratio"][0], 1.0)
        self.assertAlmostEqual(metrics["diagonal_aspect_ratio"][0], 1.0)

    def test_stretched_orthogonal_brick(self) -> None:
        coordinates = unit_cube() * np.asarray([2.0, 3.0, 4.0])
        metrics = calculate_hex8_metrics(coordinates[None, :, :])
        self.assertAlmostEqual(metrics["cubit_jacobian_m3"][0], 24.0)
        self.assertAlmostEqual(metrics["cubit_scaled_jacobian"][0], 1.0)
        self.assertAlmostEqual(metrics["specfem3d_skewness"][0], 0.0)
        self.assertAlmostEqual(metrics["element_volume_m3"][0], 24.0)
        self.assertAlmostEqual(metrics["edge_aspect_ratio"][0], 2.0)
        self.assertAlmostEqual(metrics["diagonal_aspect_ratio"][0], 1.0)

    def test_shear_has_angular_skewness(self) -> None:
        coordinates = unit_cube()
        coordinates[:, 0] += 0.5 * coordinates[:, 1]
        metrics = calculate_hex8_metrics(coordinates[None, :, :])
        self.assertGreater(metrics["specfem3d_skewness"][0], 0.0)
        self.assertGreater(metrics["cubit_scaled_jacobian"][0], 0.0)
        self.assertAlmostEqual(metrics["element_volume_m3"][0], 1.0)

    def test_inverted_connectivity_has_negative_jacobian(self) -> None:
        coordinates = unit_cube()
        coordinates[[0, 1]] = coordinates[[1, 0]]
        metrics = calculate_hex8_metrics(coordinates[None, :, :])
        self.assertLess(metrics["cubit_jacobian_m3"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
