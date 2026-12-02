"""Publication figure style for SeisNN (Matplotlib).

``apply_style`` sets fonts, spines, ticks and grid; ``format_quantitative_axes``,
``add_panel_label`` and ``save_figure`` (vector PDF plus 300 dpi PNG) finish a
figure; ``depth_colormap`` gives an ordered colormap with a neutral boundary colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
from matplotlib import colors


PAPER_RC = {
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "legend.frameon": False,
    "mathtext.fontset": "dejavusans",
    "text.usetex": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

DEPTH_COLORS = (
    "#08306b",
    "#2171b5",
    "#41b6c4",
    "#7fcdbb",
    "#f7f7f7",
    "#fee08b",
    "#fdae61",
    "#f46d43",
    "#d73027",
    "#9e0142",
    "#4d004b",
)
CATEGORY_COLORS = ("black", "red", "blue", "green")


def apply_style() -> None:
    """Apply invariant paper settings without imposing layout or limits."""
    mpl.rcParams.update(PAPER_RC)


def depth_colormap(
    *,
    maximum: float,
    neutral: float,
    name: str = "ordered_depth_with_neutral_boundary",
) -> tuple[colors.LinearSegmentedColormap, colors.Normalize]:
    """Build the established ordered-depth map for a caller-supplied range.

    ``neutral`` is the meaningful interface/boundary rendered near white. Both
    values are required so reference-dataset depths are never implicit.
    """
    maximum = float(maximum)
    neutral = float(neutral)
    if maximum <= 0.0:
        raise ValueError("maximum must be positive")
    if not 0.0 < neutral < maximum:
        raise ValueError("neutral must lie strictly between zero and maximum")

    relative_positions = (
        0.0,
        1 / 15,
        2 / 15,
        3 / 15,
        None,
        1 / 3,
        7 / 15,
        3 / 5,
        11 / 15,
        13 / 15,
        1.0,
    )
    anchor_positions = [
        neutral / maximum if value is None else value
        for value in relative_positions
    ]
    if any(
        right <= left
        for left, right in zip(anchor_positions, anchor_positions[1:])
    ):
        raise ValueError(
            "neutral is incompatible with the established anchor ordering"
        )

    cmap = colors.LinearSegmentedColormap.from_list(
        name,
        list(zip(anchor_positions, DEPTH_COLORS)),
    )
    return cmap, colors.Normalize(vmin=0.0, vmax=maximum)


def format_quantitative_axes(
    ax,
    *,
    logarithmic_x: bool = False,
    logarithmic_y: bool = False,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    xticks: Sequence[float] | None = None,
    yticks: Sequence[float] | None = None,
    compact: bool = False,
    grid: bool = True,
) -> None:
    """Format quantitative axes while leaving scientific ranges to the caller."""
    if logarithmic_x:
        ax.set_xscale("log")
    if logarithmic_y:
        ax.set_yscale("log")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if xticks is not None:
        ax.set_xticks(xticks, [f"{tick:g}" for tick in xticks])
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.tick_params(direction="out", top=False, right=False)
    if grid:
        ax.grid(
            True,
            which="both" if logarithmic_x or logarithmic_y else "major",
            linestyle="--",
            linewidth=0.50 if compact else 0.55,
            alpha=0.42 if compact else 0.45,
        )


def add_panel_label(
    ax,
    label: str,
    *,
    location: str = "upper-right",
    fontsize: float = 12,
) -> None:
    """Add a regular-weight panel label at an established placement."""
    placements = {
        "upper-right": (0.98, 0.98, "right", "top"),
        "upper-left": (0.04, 0.98, "left", "top"),
        "above-left": (0.01, 1.02, "left", "bottom"),
        "lower-left": (0.03, 0.05, "left", "bottom"),
    }
    try:
        x, y, horizontal, vertical = placements[location]
    except KeyError as exc:
        raise ValueError(f"Unknown panel-label location: {location!r}") from exc
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha=horizontal,
        va=vertical,
        fontsize=fontsize,
        fontweight="regular",
        clip_on=False,
        zorder=10,
    )


def save_figure(
    fig,
    output_base: str | Path,
    *,
    formats: Iterable[str] = ("pdf", "png"),
    dpi: int = 300,
    tight: bool = True,
) -> list[Path]:
    """Write vector PDF and/or high-resolution raster outputs."""
    base = Path(output_base).expanduser()
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for suffix in formats:
        suffix = suffix.lower().lstrip(".")
        if suffix not in {"pdf", "png", "svg"}:
            raise ValueError(f"Unsupported figure format: {suffix!r}")
        output = base.with_suffix(f".{suffix}")
        kwargs = {"facecolor": "white"}
        if tight:
            kwargs["bbox_inches"] = "tight"
        if suffix == "png":
            kwargs["dpi"] = int(dpi)
        fig.savefig(output, **kwargs)
        written.append(output)
    return written
