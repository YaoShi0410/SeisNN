"""Sphere-cavity figures in the house style: NN time series with its terms, mesh sections through the cavity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

TERM_STYLES = {
    "dipole": dict(color="black", linewidth=1.4, label="total NN (dipole)"),
    "bulk": dict(color="red", linewidth=1.1, label="bulk (compression only)"),
    "surface_cavern": dict(color="#0072B2", linewidth=1.0, linestyle="--", label="cavity wall"),
    "surface_z1": dict(color="#009E73", linewidth=1.0, linestyle="-.", label="free surface"),
    "surface_interfaces": dict(color="#CC79A7", linewidth=1.0, linestyle=":", label="layer interface"),
}


def plot_nn_time_series(*, times, terms: dict[str, np.ndarray], mass_kg: float, output_base: Path) -> list[Path]:
    """NN force on the test mass (x and z; arrays (3, n_t) [N] for a 1 N source) with its terms;
    the right axis gives the gravity perturbation F / M."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from seisnn.plotting.style import add_panel_label, apply_style, format_quantitative_axes, save_figure

    apply_style()
    figure, axes = plt.subplots(2, 1, figsize=(10.0, 7.0), sharex=True)
    peak = max(float(np.max(np.abs(values))) for values in terms.values())
    exponent = int(np.floor(np.log10(peak)))
    scale = 10.0**-exponent
    g_exponent = int(np.floor(np.log10(peak / mass_kg)))
    to_gravity = 10.0 ** (exponent - g_exponent) / mass_kg  # axis units: 10^exponent N -> 10^g_exponent m/s^2
    for axis, (component, name), label in zip(axes, ((0, "x"), (2, "z")), "ab"):
        for term, style in TERM_STYLES.items():
            if term in terms:
                axis.plot(times, terms[term][component] * scale, **style)
        axis.set_ylabel(rf"$F_{name}$ [$10^{{{exponent}}}$ N]")
        format_quantitative_axes(axis, grid=True)
        add_panel_label(axis, f"({label})", location="above-left")
        gravity = axis.secondary_yaxis("right", functions=(lambda f: f * to_gravity, lambda g: g / to_gravity))
        gravity.set_ylabel(rf"$\delta g_{name} = F_{name} / M$ [$10^{{{g_exponent}}}$ m s$^{{-2}}$]")
    axes[-1].set_xlabel(r"$t$ [s]")
    axes[-1].set_xlim(times[0], times[-1])
    axes[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    figure.tight_layout()
    paths = save_figure(figure, output_base)
    plt.close(figure)
    return paths


#: Material colours of the mesh sections (the deeper half space stays neutral grey).
MATERIAL_COLOURS = {"sediment": "#E8D5A9", "crust": "0.9"}


def plot_sphere_mesh_sections(sections: list[dict], *, center, radius: float, interfaces: list[float],
                              nn_radius: float, output_base: Path) -> list[Path]:
    """Planar mesh sections around a spherical cavity, one panel per entry of ``sections``.

    Each entry holds ``polygons``, ``materials`` (name per polygon), ``axes``,
    ``window`` (((lo, hi), (lo, hi)) in m), ``title`` and ``unit`` ("m" or "km").
    The cavity is the empty (white) void with the true sphere outlined in black; layer interfaces are dashed. Panels
    in km also show the NN integration sphere (dotted).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle, Patch

    from seisnn.plotting.style import add_panel_label, apply_style, format_quantitative_axes, save_figure

    apply_style()
    figure, panels = plt.subplots(2, 2, figsize=(12.0, 6.4), gridspec_kw={"hspace": 0.42, "wspace": 0.18})
    centre = np.asarray(center, dtype=float)
    shown = set()
    for panel, axis, section in zip("abcd", panels.ravel(), sections):
        i, j = section["axes"]
        scale = 1e-3 if section["unit"] == "km" else 1.0
        (lo_a, hi_a), (lo_b, hi_b) = section["window"]
        polygons = [polygon * scale for polygon in section["polygons"]]
        colours = [MATERIAL_COLOURS.get(name, "0.9") for name in section["materials"]]
        shown.update(section["materials"])
        wide = (hi_a - lo_a) > 2000.0
        axis.add_collection(PolyCollection(polygons, facecolors=colours, edgecolors="0.3",
                                           linewidths=0.1 if wide else 0.3, rasterized=True))
        plane = 3 - i - j  # the normal axis
        cut = radius**2 - (section["plane"] - centre[plane]) ** 2
        if cut > 0.0:
            # Outline only: the void is empty (white), and the faceted wall of the first-order
            # hexes (chords inside the sphere) stays visible against the true sphere.
            axis.add_patch(Circle((centre[i] * scale, centre[j] * scale), np.sqrt(cut) * scale, facecolor="none",
                                  edgecolor="black", linewidth=1.0, zorder=3))
        if j == 2:
            for z in interfaces:
                axis.axhline(z * scale, color="black", linewidth=0.8, linestyle="--", zorder=2)
        if section["unit"] == "km":
            axis.add_patch(Circle((centre[i] * scale, centre[j] * scale), nn_radius * scale, facecolor="none",
                                  edgecolor="#0072B2", linewidth=1.0, linestyle=":", zorder=3))
        format_quantitative_axes(axis, xlim=(lo_a * scale, hi_a * scale), ylim=(lo_b * scale, hi_b * scale),
                                 grid=False)
        axis.set_aspect("equal")
        axis.ticklabel_format(useOffset=False, style="plain")
        axis.set_xlabel(f"${'xyz'[i]}$ [{section['unit']}]")
        axis.set_ylabel(f"${'xyz'[j]}$ [{section['unit']}]")
        axis.set_title(section["title"], fontsize=10)
        add_panel_label(axis, f"({panel})", location="above-left")
    handles = [Patch(facecolor=MATERIAL_COLOURS.get(name, "0.9"), edgecolor="0.3", label=name)
               for name in MATERIAL_COLOURS if name in shown]
    handles += [Patch(facecolor="white", edgecolor="black", label="cavity")]
    if interfaces:
        handles.append(plt.Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="layer interface"))
    handles.append(plt.Line2D([], [], color="#0072B2", linestyle=":", linewidth=1.0, label="NN integration sphere"))
    figure.legend(handles=handles, frameon=False, loc="upper center", ncol=len(handles), fontsize=9,
                  bbox_to_anchor=(0.5, 0.02), handlelength=1.6, columnspacing=1.2)
    written = save_figure(figure, Path(output_base))
    plt.close(figure)
    return written


def sphere_mesh_figure(corners, *, center, radius: float, materials: list[dict], lower, upper,
                       absorbing_width: float, nn_radius: float, output_base: Path) -> list[Path]:
    """Sections through a spherical cavity: x-z and x-y close up, x-z at +-600 m, and the physical
    domain (without the absorbing layers) in km; elements coloured by material.

    ``corners`` (elements, 8, 3) [m]; ``materials`` top to bottom with ``top_z``
    for every layer but the first.
    """
    from seisnn.mesh.sections import slice_hexes

    corners = np.asarray(corners, dtype=np.float64)
    centre, radius = np.asarray(center, dtype=float), float(radius)
    interfaces = [float(material["top_z"]) for material in materials[1:]]
    tops = [np.inf, *interfaces, -np.inf]
    z = corners.mean(axis=1)[:, 2]
    material = np.empty(z.size, dtype=object)
    for layer, top, bottom in zip(materials, tops, tops[1:]):
        material[(z < top) & (z > bottom)] = layer["name"]
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    width = float(absorbing_width)
    physical_lower = lower + np.array([width, width, width])
    physical_upper = upper - np.array([width, width, 0.0])
    near, middle = 4.0 * radius, 600.0  # every window is 2:1, as the physical domain (6 km by 3 km)
    specs = [((0, 2), 1, (near, 0.5 * near), "m"), ((0, 1), 2, (near, 0.5 * near), "m"),
             ((0, 2), 1, (middle, 0.6 * middle), "m"), ((0, 2), 1, None, "km")]
    sections = []
    for axes, normal, half, unit in specs:
        if half is None:
            window = tuple((physical_lower[a], physical_upper[a]) for a in axes)
        else:
            window = tuple((max(centre[a] - h, lower[a]), min(centre[a] + h, upper[a])) for a, h in zip(axes, half))
        # Just beside the centre: structured meshes (Cubit) have element faces on the planes through it.
        plane = centre[normal] + 1.0e-3 * radius
        polygons, elements = slice_hexes(corners, normal, plane, window=window, return_elements=True)
        sections.append({"polygons": polygons, "materials": list(material[elements]), "axes": axes,
                         "window": window, "plane": plane, "unit": unit,
                         "title": f"section at ${'xyz'[normal]}$ = {centre[normal]:.0f} m"})
    return plot_sphere_mesh_sections(sections, center=centre, radius=radius, interfaces=interfaces,
                                     nn_radius=float(nn_radius), output_base=Path(output_base))
