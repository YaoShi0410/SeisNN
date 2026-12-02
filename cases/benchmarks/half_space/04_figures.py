#!/usr/bin/env python3
"""Step 4 - figure: the NN forces (house style, PDF + PNG in figures/).

Bulk NN (compression only), dipole NN (total) and, for a homogeneous medium, the
plane-wave predictions 4π, 8π/3 and -4π/3 × G ρ M ξ from the displacement ξ at the
test mass, from the direct P arrival minus 1 s to the end of the record.

    python 04_figures.py
"""

import sys
from pathlib import Path

import yaml

import seisnn
from seisnn.analysis.analytic import nn_figure_data
from seisnn.plotting import plot_forces

HERE = Path(__file__).resolve().parent


def main() -> int:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    run = HERE / "output" / cfg["run"]
    forces = seisnn.load_forces(run / "nn" / "results.h5")
    data = nn_figure_data(forces, mesh_file=run / "mesh" / "mesh.h5", meta_file=run / "sim" / "salvus" / "meta.json",
                          plot_cfg=cfg["figures"]["nn_plot"], config_vp=cfg["materials"][-1]["vp"])
    for path in plot_forces(forces, HERE / "figures" / "NN_forces", predictions=data.predictions,
                            limits=data.limits):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
