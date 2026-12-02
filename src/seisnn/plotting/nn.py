"""NN force figures in the house style.

Bulk and dipole NN plus, for a homogeneous medium, the three plane-wave predictions,
in the time window from the direct P arrival minus a lead time. ``dipole`` is
the total NN inside the integration sphere (black); ``bulk`` is the
compression-only term (red). Forces are for a 1 N source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from seisnn.io.results import Forces

#: Plane-wave prediction curves: label, colour (Okabe-Ito), line style.
PREDICTION_STYLES = {
    "bulk": (r"bulk prediction, $4\pi\,G\rho M\xi$", "#009E73", (0, (5, 2))),
    "bulk+cavern": (r"bulk + cavity prediction, $\frac{8\pi}{3}\,G\rho M\xi$", "#E69F00", "-."),
    "cavern": (r"cavity prediction, $-\frac{4\pi}{3}\,G\rho M\xi$", "#CC79A7", (0, (1, 1.5))),
}


def _power_of_ten(values: np.ndarray) -> int:
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    return int(np.floor(np.log10(peak))) if peak > 0.0 else 0


def plot_forces(
    forces: Forces,
    output_base: Path,
    *,
    predictions: list[dict[str, np.ndarray]] | None = None,
    limits: list[tuple[float, float]] | None = None,
) -> list[Path]:
    """Write ``<output_base>.pdf`` and ``.png``: one panel per test mass.

    ``predictions`` holds, per test mass, the plane-wave curves of
    :func:`seisnn.analysis.analytic.plane_wave_predictions`; ``limits`` the
    ``(tmin, tmax)`` per test mass (default: the whole record).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from seisnn.plotting.style import add_panel_label, apply_style, format_quantitative_axes, save_figure

    apply_style()
    n_masses = forces.dipole.shape[0]
    shown = [forces.dipole.ravel(), forces.bulk.ravel()]
    if predictions:
        shown += [curve.ravel() for per_mass in predictions for curve in per_mass.values()]
    exponent = _power_of_ten(np.concatenate(shown))
    scale = 10.0**-exponent
    figure, axes = plt.subplots(n_masses, 1, figsize=(9.0, 3.4 * n_masses + 0.6), squeeze=False)
    for index, axis in enumerate(axes[:, 0]):
        axis.plot(forces.time, forces.bulk[index] * scale, color="red", linewidth=1.1,
                  label="bulk NN (compression only)")
        axis.plot(forces.time, forces.dipole[index] * scale, color="black", linewidth=1.3,
                  label="dipole NN (total)")
        if predictions:
            for name, curve in predictions[index].items():
                label, colour, style = PREDICTION_STYLES[name]
                axis.plot(forces.time, curve * scale, color=colour, linestyle=style, linewidth=1.2, label=label)
        tmin, tmax = limits[index] if limits else (float(forces.time[0]), float(forces.time[-1]))
        format_quantitative_axes(axis, xlim=(tmin, tmax))
        axis.set_xlabel(r"$t$ [s]")
        axis.set_ylabel(rf"$F$ [$10^{{{exponent}}}$ N]")
        position = ", ".join(f"{value:g}" for value in forces.positions[index])
        orientation = ", ".join(f"{value:g}" for value in forces.orientations[index])
        axis.set_title(f"{forces.names[index]} at ({position}) m, along ({orientation}); 1 N source",
                       loc="left", fontsize=10)
        if n_masses > 1:
            add_panel_label(axis, f"({chr(ord('a') + index)})", location="above-left")
        if index == 0:
            axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, fontsize=10)
    written = save_figure(figure, Path(output_base))
    plt.close(figure)
    return written
