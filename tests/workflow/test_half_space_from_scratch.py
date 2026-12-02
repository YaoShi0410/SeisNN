"""The half-space case scripts from scratch on the local Salvus site (a scaled-down benchmark).

01_model.py -> 02_simulate.py --dry-run -> 02_simulate.py -> 03_nn.py -> 04_figures.py in a
copy of the case folder whose config.yaml is reduced (minutes on a laptop): smaller domain,
1 Hz mesh, 0.4 Hz Ricker, 1.2 km NN sphere. Not comparable with the benchmark.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from helpers import HALF_SPACE, copy_case, require_paths, require_salvus

import seisnn

pytestmark = [pytest.mark.salvus, pytest.mark.slow]


def reduced_case(tmp_path: Path) -> Path:
    case_dir = copy_case(tmp_path)
    cfg = yaml.safe_load((case_dir / "config.yaml").read_text())
    cfg["run"] = "reduced"
    cfg["domain"] = {"lower": [-3000.0, -3000.0, -6000.0], "upper": [11000.0, 11000.0, 0.0]}
    cfg["mesh"]["frequency"] = 1.0
    sim = cfg["simulation"]
    sim.update(site="local", ranks=4, wall_time=1800, end_time=10.0)
    sim["wavelet"] = {"frequency": 0.4, "time_shift": 2.5}
    sim["attenuation"] = {"frequency": 1.0, "reference_frequency": 0.5}
    sim["absorbing"]["width"] = 2000.0
    sim["volume_output"].update(sampling_frequency=10.0, roi={"center": [6000.0, 6000.0, -1500.0], "radius": 4000.0})
    cfg["test_masses"]["positions"] = [[6000.0, 6000.0, -1500.0]]
    cfg["nn"]["outer_radius"] = 1200.0
    (case_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return case_dir


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, env=dict(os.environ))
    assert result.returncode == 0, f"{command} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    return result.stdout


def test_scripts_from_scratch(tmp_path):
    require_paths(HALF_SPACE / "01_model.py")
    require_salvus()
    case_dir = reduced_case(tmp_path)
    for script, extra in (("01_model.py", []), ("02_simulate.py", ["--dry-run"]), ("02_simulate.py", []),
                          ("03_nn.py", []), ("04_figures.py", [])):
        run([sys.executable, str(case_dir / script), *extra], cwd=case_dir)
    run_dir = case_dir / "output" / "reduced"
    assert (run_dir / "sim" / "salvus" / "volume_output.h5").is_file()
    assert (run_dir / "mesh" / "config.yaml").is_file() and (run_dir / "sim" / "config.yaml").is_file()
    forces = seisnn.load_forces(run_dir / "nn" / "results.h5")
    assert forces.dipole.shape == forces.bulk.shape == (1, forces.time.size) and forces.time.size > 50
    assert np.all(np.isfinite(forces.dipole)) and np.max(np.abs(forces.dipole)) > 0.0
    assert forces.attrs["strategy"] == "affine" and forces.attrs["config"]["run"] == "reduced"
    assert {p.name for p in (case_dir / "figures").glob("NN_forces.*")} == {"NN_forces.pdf", "NN_forces.png"}
    assert (case_dir / "figures" / "observation_system.png").is_file()
    # Never overwritten: a second NN call leaves the result alone.
    before = (run_dir / "nn" / "results.h5").stat().st_mtime_ns
    assert "nothing to do" in run([sys.executable, str(case_dir / "03_nn.py")], cwd=case_dir)
    assert (run_dir / "nn" / "results.h5").stat().st_mtime_ns == before
