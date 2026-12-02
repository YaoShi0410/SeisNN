#!/usr/bin/env python3
"""Step 4 - figure nn_time_series: NN force and gravity perturbation at the test mass with the bulk and
surface terms (cavity wall, free surface, layer interface); house style, PDF + PNG in figures/.

    python 04_figures.py
"""

import sys
from pathlib import Path

import yaml

import seisnn
from seisnn.analysis.vectors import vector_view
from seisnn.plotting.sphere import plot_nn_time_series

HERE = Path(__file__).resolve().parent


def main() -> int:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    forces = vector_view(seisnn.load_forces(HERE / "output" / cfg["run"] / "nn" / "results.h5"))
    terms = {name: values[0] for name, values in forces.terms.items() if name != "local_displacement"}
    for path in plot_nn_time_series(times=forces.time, terms=terms, mass_kg=forces.mass_kg,
                                    output_base=HERE / "figures" / "nn_time_series"):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
