"""Exactness of the GLL machinery on analytic cases."""

import numpy as np

from seisnn.nn.geometry import locate_native_point, native_gll_geometry
from seisnn.nn.gll import gll_nodes_weights_derivative
from seisnn.nn.gradient import displacement_gradient_from_gll


def test_gll_order4_nodes_and_weights():
    nodes, weights, derivative = gll_nodes_weights_derivative(5)
    expected_nodes = np.array([-1.0, -np.sqrt(3.0 / 7.0), 0.0, np.sqrt(3.0 / 7.0), 1.0])
    np.testing.assert_allclose(np.sort(nodes), expected_nodes, atol=1e-14)
    expected_weights = {-1.0: 0.1, 1.0: 0.1, 0.0: 32.0 / 45.0}
    for node, weight in zip(nodes, weights):
        target = expected_weights.get(round(node, 12), 49.0 / 90.0)
        assert abs(weight - target) < 1e-14
    assert abs(weights.sum() - 2.0) < 1e-14
    np.testing.assert_allclose(derivative @ np.ones(5), 0.0, atol=1e-13)
    np.testing.assert_allclose(derivative @ nodes, 1.0, atol=1e-13)
    np.testing.assert_allclose(derivative @ nodes**4, 4 * nodes**3, atol=1e-12)


def affine_element(scale=(3.0, 5.0, 7.0), shift=(10.0, -2.0, 4.0)):
    nodes = gll_nodes_weights_derivative(5)[0]
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
    coords = np.asarray(shift) + 0.5 * (grid + 1.0) * np.asarray(scale)
    return coords.reshape(1, 125, 3)


def test_native_volume_and_gradient_exact_for_polynomials():
    coords = affine_element()
    weights, order, derivative, inverse_jacobian = native_gll_geometry(coords)
    assert order == 4
    assert abs(weights.sum() - 3.0 * 5.0 * 7.0) < 1e-11
    x, y, z = coords[0].T
    field = np.stack([x**2 * y, y * z, z**3], axis=0)          # degree <= 4 per axis
    displacement = field[None, None, :, :]
    gradient = displacement_gradient_from_gll(
        displacement=displacement, derivative=derivative, inverse_jacobian=inverse_jacobian
    ).reshape(3, 3, 125)
    expected = np.array([
        [2 * x * y, x**2, 0 * x],
        [0 * x, z, y],
        [0 * x, 0 * x, 3 * z**2],
    ])
    np.testing.assert_allclose(gradient, expected, rtol=1e-11, atol=1e-9)


def test_locate_native_point_interpolates_exactly():
    coords = affine_element()
    point = np.array([11.3, 0.7, 9.9])
    element, weights, residual = locate_native_point(coords, point)
    assert element == 0 and residual < 1e-8
    np.testing.assert_allclose(weights @ coords[0], point, atol=1e-9)
