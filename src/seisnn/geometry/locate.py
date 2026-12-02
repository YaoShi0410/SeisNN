"""Point location in first-order (Hex8) elements given in Salvus tensor order."""

from __future__ import annotations

import numpy as np

# Salvus first-order hex nodes use tensor order n = i + 2 j + 4 k.
_TENSOR_CORNERS = np.asarray(
    [[i, j, k] for k in (-1.0, 1.0) for j in (-1.0, 1.0) for i in (-1.0, 1.0)],
    dtype=np.float64,
)


def _trilinear(reference: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position and Jacobian of a tensor-ordered Hex8 at one reference point."""
    factors = 1.0 + _TENSOR_CORNERS * reference[None, :]
    shape = np.prod(factors, axis=1) / 8.0
    derivative = np.empty((8, 3))
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        derivative[:, axis] = (
            _TENSOR_CORNERS[:, axis] * factors[:, others[0]] * factors[:, others[1]] / 8.0
        )
    return shape @ nodes, nodes.T @ derivative


def locate_point(element_nodes: np.ndarray, point: np.ndarray, *, tolerance: float = 1.0e-6):
    """Return (element, reference coordinates) of the hex containing ``point``.

    ``element_nodes`` has shape (element, 8, 3) in Salvus tensor order.
    Returns ``None`` when no element contains the point, i.e. it lies in the
    cavern void or outside the domain.
    """
    lower = element_nodes.min(axis=1) - tolerance
    upper = element_nodes.max(axis=1) + tolerance
    candidates = np.flatnonzero(np.all((point >= lower) & (point <= upper), axis=1))
    for element in candidates:
        nodes = element_nodes[element]
        reference = np.zeros(3)
        for _ in range(30):
            position, jacobian = _trilinear(reference, nodes)
            residual = position - point
            if np.linalg.norm(residual) <= tolerance:
                break
            try:
                reference -= np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError:
                break
        position, _ = _trilinear(reference, nodes)
        if (
            np.linalg.norm(position - point) <= tolerance
            and np.all(np.abs(reference) <= 1.0 + 1.0e-9)
        ):
            return int(element), reference
    return None
