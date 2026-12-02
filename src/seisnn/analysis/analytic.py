"""Plane-wave NN predictions and plot time limits (full and half space).

For a plane wave in an unbounded homogeneous medium and a test-mass displacement
ξ along the sensing direction:

* bulk prediction, no cavity, P wave:   4π   G ρ M ξ
* bulk + cavity, P wave:                 8π/3 G ρ M ξ
* cavity term (P or S wave):            -4π/3 G ρ M ξ

They hold only within the window of one phase (e.g. the direct P wave); the
figure draws them over the whole record. ``nn_figure_data`` collects the
predictions and the time limits of the NN force figure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from seisnn.constants import GRAVITATIONAL_CONSTANT
from seisnn.io.meta import read_timing
from seisnn.io.salvus_mesh import read_medium_summary

#: Coefficients of G ρ M ξ (4π written as 12π/3).
PREDICTION_COEFFICIENTS = {
    "bulk": 12.0 * np.pi / 3.0,
    "bulk+cavern": 8.0 * np.pi / 3.0,
    "cavern": -4.0 * np.pi / 3.0,
}


def analytical_mode(value: object) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value).strip().lower()
    aliases = {"true": "on", "false": "off", "yes": "on", "no": "off"}
    mode = aliases.get(mode, mode)
    if mode not in {"auto", "on", "off"}:
        raise ValueError(
            "newtonian_noise.plot.analytical_predictions must be auto, on, or off"
        )
    return mode


def plot_limits(
    *,
    plot_cfg: dict,
    times: np.ndarray,
    location: np.ndarray,
    sources: list[tuple[np.ndarray, float]],
    homogeneous_vp: float | None,
) -> tuple[float, float]:
    configured_minimum = plot_cfg.get("tmin_s")
    configured_maximum = plot_cfg.get("tmax_s")
    if configured_minimum is not None:
        minimum = float(configured_minimum)
    elif homogeneous_vp is not None and sources:
        arrivals = [
            shift + np.linalg.norm(location - source_location) / homogeneous_vp
            for source_location, shift in sources
        ]
        lead = float(plot_cfg.get("p_arrival_lead_s", 1.0))
        if not np.isfinite(lead) or lead < 0.0:
            raise ValueError("newtonian_noise.plot.p_arrival_lead_s must be non-negative")
        minimum = min(arrivals) - lead
    else:
        minimum = float(times[0])
    maximum = (
        float(configured_maximum)
        if configured_maximum is not None
        else float(times[-1])
    )
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
        raise ValueError("Plot limits must be finite and satisfy tmin_s < tmax_s")
    return minimum, maximum


def plane_wave_predictions(local_displacement: np.ndarray, common_factor: float) -> dict[str, np.ndarray]:
    """``{name: coefficient * common_factor * local_displacement}`` with ``common_factor = G ρ M``."""
    return {
        "bulk": (12.0 * np.pi / 3.0) * common_factor * local_displacement,
        "bulk+cavern": (8.0 * np.pi / 3.0) * common_factor * local_displacement,
        "cavern": (-4.0 * np.pi / 3.0) * common_factor * local_displacement,
    }


@dataclass
class NNFigureData:
    """Everything the NN figure shows, per test mass."""

    time: np.ndarray
    predictions: list[dict[str, np.ndarray]] | None   # per test mass, or None when omitted
    common_factors: list[float] | None
    limits: list[tuple[float, float]]
    homogeneous: bool
    density: float | None
    medium: str


def nn_figure_data(
    forces,
    *,
    mesh_file: Path,
    meta_file: Path,
    plot_cfg: dict,
    config_vp: float | None = None,
) -> NNFigureData:
    """Plane-wave predictions and time limits of the NN force figure.

    Predictions are shown only for a spatially homogeneous mesh (``auto``) and
    need ``forces.extra["local_displacement"]`` (affine strategy).
    """
    time, sources = read_timing(Path(meta_file), forces.dipole.shape[1])
    homogeneous, density, mesh_vp, medium_description = read_medium_summary(Path(mesh_file))
    mode = analytical_mode(plot_cfg.get("analytical_predictions", "auto"))
    if mode == "on" and not homogeneous:
        raise ValueError(
            "Analytical predictions were requested but require a homogeneous "
            f"medium ({medium_description})"
        )
    show_analytical = homogeneous and mode != "off"
    predictions = common_factors = None
    if show_analytical:
        if "local_displacement" not in forces.extra:
            raise ValueError("Analytical predictions need the local displacement (affine strategy)")
        local_displacement = forces.extra["local_displacement"]
        common_factors, predictions = [], []
        for index in range(forces.dipole.shape[0]):
            common_factor = GRAVITATIONAL_CONSTANT * float(density) * float(forces.mass_kg[index])
            common_factors.append(common_factor)
            predictions.append(plane_wave_predictions(local_displacement[index], common_factor))
    homogeneous_vp = None
    if homogeneous:
        homogeneous_vp = mesh_vp
        if homogeneous_vp is None or homogeneous_vp <= 0.0:
            homogeneous_vp = config_vp
    limits = [
        plot_limits(plot_cfg=plot_cfg, times=time, location=location, sources=sources,
                    homogeneous_vp=homogeneous_vp)
        for location in forces.positions
    ]
    return NNFigureData(time=time, predictions=predictions, common_factors=common_factors, limits=limits,
                        homogeneous=homogeneous, density=density, medium=medium_description)
