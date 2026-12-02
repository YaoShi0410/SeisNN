"""Figures in a common house style (:mod:`seisnn.plotting.style`).

:func:`plot_forces` (NN force time series) and :func:`plot_observation` (domain,
source, test masses); case figures in :mod:`seisnn.plotting.sphere` and :mod:`seisnn.plotting.cuboid`; style helpers in :mod:`seisnn.plotting.style`.
"""

from seisnn.plotting.nn import plot_forces
from seisnn.plotting.observation import plot_observation

__all__ = ["plot_forces", "plot_observation"]
