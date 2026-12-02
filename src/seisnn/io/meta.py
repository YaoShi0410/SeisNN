"""Salvus ``meta.json``: the exact stored time axis and source time shifts.

``meta.json`` also contains a licence token; never copy it into tracked files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_time_axis(metadata_file: Path, number_of_times: int) -> np.ndarray:
    """Reconstruct the exact stored time samples [s] from Salvus run metadata."""
    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"Missing {metadata_file}; exact volume-output times are unavailable"
        )
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    run_input = metadata["forward_run_input"]
    wave_equation = run_input["physics"]["wave_equation"]
    volume_data = run_input["output"]["volume_data"]
    start = float(wave_equation["start_time_in_seconds"])
    time_step = float(wave_equation["time_step_in_seconds"])
    output_steps = int(volume_data["sampling_interval_in_time_steps"])
    sampling_interval = time_step * output_steps
    if not np.isfinite(sampling_interval) or sampling_interval <= 0.0:
        raise ValueError("Invalid volume-output sampling interval in meta.json")
    return start + np.arange(number_of_times, dtype=np.float64) * sampling_interval


def read_timing(
    metadata_file: Path, number_of_times: int
) -> tuple[np.ndarray, list[tuple[np.ndarray, float]]]:
    """Time axis [s] plus ``(location [m], time shift [s])`` for every point source."""
    if not metadata_file.is_file():
        raise FileNotFoundError(f"Missing simulation metadata: {metadata_file}")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    run_input = metadata["forward_run_input"]
    wave_equation = run_input["physics"]["wave_equation"]
    volume_data = run_input["output"]["volume_data"]
    interval = float(wave_equation["time_step_in_seconds"]) * int(
        volume_data["sampling_interval_in_time_steps"]
    )
    if not np.isfinite(interval) or interval <= 0.0:
        raise ValueError("Volume-output sampling interval must be positive")
    times = float(wave_equation["start_time_in_seconds"]) + (
        np.arange(number_of_times, dtype=np.float64) * interval
    )
    raw_sources = wave_equation.get("point_source", [])
    if isinstance(raw_sources, dict):
        raw_sources = list(raw_sources.values())
    sources = []
    for source in raw_sources:
        location = np.asarray(source.get("location"), dtype=np.float64)
        if location.shape != (3,) or not np.all(np.isfinite(location)):
            continue
        source_time_function = source.get("source_time_function", {})
        shift = float(source_time_function.get("time_shift_in_seconds", 0.0))
        if np.isfinite(shift):
            sources.append((location, shift))
    return times, sources


def salvus_version(metadata_file: Path) -> str | None:
    """Salvus version recorded in ``meta.json`` if present (searched shallowly)."""
    metadata = json.loads(Path(metadata_file).read_text(encoding="utf-8"))
    for key in ("salvus_version", "version"):
        if isinstance(metadata.get(key), str):
            return metadata[key]
    statistics = metadata.get("run_statistics", {})
    if isinstance(statistics, dict) and isinstance(statistics.get("salvus_version"), str):
        return statistics["salvus_version"]
    return None
