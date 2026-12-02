"""Observation-system figure: domain, source, test masses and NN spheres (house style)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_observation(*, lower, upper, absorbing_width: float, sources, test_masses, nn_radius: float,
                     cavity=None, octants=None,
                     output_base) -> list[Path]:
    """Map view and vertical section (x-z) in absolute km coordinates; PDF + PNG.

    ``lower``/``upper``: the mesh box [m], with absorbing layers of
    ``absorbing_width`` on every face but the top. ``sources`` and ``test_masses``:
    positions (n, 3) [m]; the NN sphere (``nn_radius``) of every
    test mass is dashed (with more than ten, only the one nearest the cavity
    centre). A :class:`seisnn.Cuboid` ``cavity`` adds a zoomed x-z section in
    metres (c); ``octants`` (signs, e.g. ``[[-1, -1, 1]]``) limits the test
    masses shown to those octants of the cuboid.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from seisnn.plotting.style import add_panel_label, apply_style, save_figure

    apply_style()
    km = 1.0e-3
    from seisnn.options import Cuboid

    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    width = float(absorbing_width)
    positions = np.unique(np.atleast_2d(np.asarray(test_masses, dtype=float)), axis=0)
    cuboid = isinstance(cavity, Cuboid)
    if cuboid and octants:
        relative = positions - np.asarray(cavity.center, dtype=float)
        keep = np.zeros(len(positions), dtype=bool)
        for octant in octants:
            keep |= np.all(relative * np.asarray(octant, dtype=float) >= -1e-9, axis=1)
        positions = positions[keep]
    spheres = positions
    if len(positions) > 10:
        reference = np.asarray(getattr(cavity, "center", positions.mean(axis=0)), dtype=float)
        spheres = positions[[int(np.argmin(np.linalg.norm(positions - reference, axis=1)))]]
    sources = np.atleast_2d(np.asarray(sources, dtype=float))
    if cuboid:
        figure, (top, side, zoom) = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"wspace": 0.38})
    else:
        figure, (top, side) = plt.subplots(1, 2, figsize=(10.0, 4.6))
    for axis, (i, j), labels in ((top, (0, 1), (r"$x$ [km]", r"$y$ [km]")), (side, (0, 2), (r"$x$ [km]", r"$z$ [km]"))):
        axis.add_patch(plt.Rectangle((lower[i] * km, lower[j] * km), (upper[i] - lower[i]) * km,
                                     (upper[j] - lower[j]) * km, facecolor="0.9", edgecolor="black", linewidth=0.8,
                                     label="absorbing layer"))
        inner_lo = [lower[i] + width, lower[j] + width]
        inner_hi = [upper[i] - width, upper[j] - (width if j != 2 else 0.0)]
        axis.add_patch(plt.Rectangle((inner_lo[0] * km, inner_lo[1] * km), (inner_hi[0] - inner_lo[0]) * km,
                                     (inner_hi[1] - inner_lo[1]) * km, facecolor="white", edgecolor="none"))
        for position in spheres:
            axis.add_patch(plt.Circle((position[i] * km, position[j] * km), float(nn_radius) * km,
                                      facecolor="none", edgecolor="black", linestyle="--", linewidth=0.8))
        axis.scatter(sources[:, i] * km, sources[:, j] * km, marker="o", s=60, color="#D55E00", zorder=5,
                     label="source")
        axis.scatter(positions[:, i] * km, positions[:, j] * km, marker="x", s=72, linewidths=1.8, color="black",
                     zorder=6, label="test mass (NN sphere dashed)")
        axis.set_xlim(lower[i] * km, upper[i] * km)
        axis.set_ylim(lower[j] * km, upper[j] * km)
        axis.set_aspect("equal")
        axis.set_xlabel(labels[0])
        axis.set_ylabel(labels[1])
        axis.ticklabel_format(useOffset=False)
    top.set_title("map view", fontsize=10)
    side.set_title(rf"section at $y$ = {spheres[0][1] * km:g} km", fontsize=10)
    add_panel_label(top, "(a)", location="above-left")
    add_panel_label(side, "(b)", location="above-left")
    legend_axis = side
    if cuboid:
        lower_c, upper_c = cavity.lower, cavity.upper
        zoom.add_patch(plt.Rectangle((lower_c[0], lower_c[2]), upper_c[0] - lower_c[0], upper_c[2] - lower_c[2],
                                     facecolor="white", edgecolor="black", linewidth=1.0, label="cavern"))
        zoom.scatter(positions[:, 0], positions[:, 2], marker="x", s=24, linewidths=1.0, color="black", zorder=6)
        margin = 0.15 * (upper_c[0] - lower_c[0])
        zoom.set_xlim(lower_c[0] - margin, upper_c[0] + margin)
        zoom.set_ylim(lower_c[2] - margin, upper_c[2] + margin)
        zoom.set_facecolor("0.9")
        zoom.set_aspect("equal")
        zoom.set_xlabel(r"$x$ [m]")
        zoom.set_ylabel(r"$z$ [m]")
        zoom.ticklabel_format(useOffset=False, style="plain")
        shown = "" if not octants else ", octant " + ", ".join(
            "(" + ", ".join(f"{'+' if sign > 0 else '-'}{axis}" for sign, axis in zip(octant, "xyz")) + ")"
            for octant in octants)
        zoom.set_title(f"{len(positions)} test masses{shown}", fontsize=10)
        add_panel_label(zoom, "(c)", location="above-left")
        legend_axis = zoom
    handles, labels = side.get_legend_handles_labels()
    if cuboid:
        extra_handles, extra_labels = zoom.get_legend_handles_labels()
        handles, labels = handles + extra_handles, labels + extra_labels
    legend_axis.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                       fontsize=10)
    written = save_figure(figure, Path(output_base))
    plt.close(figure)
    return written
