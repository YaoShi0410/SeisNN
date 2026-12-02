"""Planar sections through a hexahedral mesh: the polygon each element cuts from a plane."""

from __future__ import annotations

import numpy as np

#: Edges of a tensor-ordered Hex8 (corner n = i + 2 j + 4 k): pairs that differ in one index.
TENSOR_EDGES = np.array([(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
                         (0, 4), (1, 5), (2, 6), (3, 7)])


def slice_hexes(corners: np.ndarray, axis: int, value: float, *, window=None, return_elements: bool = False):
    """Polygons (k, 2) cut from the plane ``x[axis] = value`` by tensor-ordered Hex8 ``corners`` (E, 8, 3).

    Coordinates are the two remaining axes in increasing order. ``window`` =
    ((lo_a, hi_a), (lo_b, hi_b)) keeps only elements overlapping that rectangle.
    Elements with a face exactly in the plane are cut just above it: pass a
    value between element faces where that matters. ``return_elements`` also
    returns the index of the element of each polygon.
    """
    corners = np.asarray(corners, dtype=np.float64)
    others = [a for a in range(3) if a != axis]
    lower, upper = corners.min(axis=1), corners.max(axis=1)
    hit = (lower[:, axis] < value) & (upper[:, axis] > value)
    if window is not None:
        for k, (lo, hi) in zip(others, window):
            hit &= (upper[:, k] > lo) & (lower[:, k] < hi)
    polygons, elements = [], []
    for index, element in zip(np.flatnonzero(hit), corners[hit]):
        a, b = element[TENSOR_EDGES[:, 0]], element[TENSOR_EDGES[:, 1]]
        da, db = a[:, axis] - value, b[:, axis] - value
        crossing = da * db < 0.0
        t = da[crossing] / (da[crossing] - db[crossing])
        points = a[crossing] + t[:, None] * (b[crossing] - a[crossing])
        points = np.unique(np.round(points[:, others], 9), axis=0)
        if len(points) < 3:
            continue
        centre = points.mean(axis=0)
        order = np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))
        polygons.append(points[order])
        elements.append(index)
    return (polygons, np.asarray(elements, dtype=int)) if return_elements else polygons
