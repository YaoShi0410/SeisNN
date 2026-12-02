"""Synthetic wavefields for examples and tests (no Salvus needed)."""

from __future__ import annotations

import numpy as np

from seisnn.nn.gll import gll_nodes_weights_derivative
from seisnn.volume import Volume


def gll_box(lower, upper, element_size: float, order: int = 4) -> np.ndarray:
    """GLL coordinates (elements, (order + 1)^3, 3) [m] of a box of cubic elements, in Salvus' point order."""
    nodes = gll_nodes_weights_derivative(order + 1)[0]
    lower = np.asarray(lower, dtype=np.float64)
    h = float(element_size)
    counts = np.rint((np.asarray(upper, dtype=np.float64) - lower) / h).astype(int)
    local = (nodes + 1.0) / 2.0 * h
    grid = np.stack(np.meshgrid(local, local, local, indexing="ij"), axis=-1).reshape(-1, 3)
    origins = lower + h * np.stack(np.meshgrid(*(np.arange(c) for c in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    return origins[:, None, :] + grid[None]


def ricker(t, frequency: float):
    """Ricker wavelet of centre ``frequency`` [Hz], peak at t = 0."""
    a = (np.pi * float(frequency) * np.asarray(t, dtype=float)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def plane_wave_volume(*, half_width: float = 1000.0, element_size: float = 100.0, vp: float = 3000.0,
                      rho: float = 2700.0, frequency: float = 2.0, amplitude: float = 1.0e-9,
                      direction=(1.0, 0.0, 0.0), times=None) -> Volume:
    """A plane P wave in a homogeneous cube centred on the origin, as an in-memory :class:`~seisnn.Volume`.

    Displacement ``amplitude * d * ricker(t - d.x / vp)`` along the propagation
    direction ``d``; the wave crosses the origin at t = 0. Default times: -1 s to
    1 s in steps of 0.02 s.
    """
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    times = np.arange(-1.0, 1.0 + 1e-9, 0.02) if times is None else np.asarray(times, dtype=np.float64)
    coordinates = gll_box([-half_width] * 3, [half_width] * 3, element_size)
    delay = coordinates @ direction / float(vp)  # (elements, points)
    pulse = amplitude * ricker(times[:, None, None] - delay[None], frequency)  # (times, elements, points)
    displacement = pulse[:, :, None, :] * direction[None, None, :, None]  # (times, elements, 3, points)
    density = np.full(coordinates.shape[:2], float(rho))
    return Volume.from_arrays(coordinates, displacement, density, times)
