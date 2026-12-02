"""Planar sections through hexahedral meshes (seisnn.mesh.sections)."""

import numpy as np

from helpers import box_elements
from seisnn.mesh.sections import slice_hexes


def test_section_of_a_cubic_grid_tiles_the_plane():
    _, corners = box_elements([0.0, 0.0, 0.0], [4.0, 3.0, 2.0], 1.0)
    polygons = slice_hexes(corners, 2, 0.5)
    assert len(polygons) == 12
    areas = [0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) for p in polygons]
    np.testing.assert_allclose(areas, 1.0)
    window = slice_hexes(corners, 0, 1.5, window=((0.0, 1.0), (0.0, 2.0)))
    assert len(window) == 2 and all(p.shape == (4, 2) for p in window)
